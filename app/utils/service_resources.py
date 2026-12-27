"""采集任务相关的本机服务进程和 Docker 容器资源。"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter, time
from urllib.parse import quote, urlsplit

import httpx

from app.config import get_settings

try:
    import psutil
except ImportError:
    psutil = None


_PROJECT_DIR = Path(__file__).resolve().parents[2]
_MIB = 2**20


@dataclass
class Snapshot:
    # PID 与启动时间共同标识进程；容器使用 Docker ID（启动时间置零）。
    cpu: dict[tuple[str, float], float]
    memory: int
    timestamp: float = field(default_factory=perf_counter)
    wall_time: float = field(default_factory=time)
    partial: bool = False


class ResourceSeries:
    def __init__(self):
        self.first = None
        self.last = None
        self.baseline = None
        self.peak = None
        self.cpu_seconds = 0.0
        self.count = 0
        self.partial = False

    def observe(self, snapshot: Snapshot | None, *, initial: bool = False):
        if snapshot is None:
            self.partial = True
            return
        if initial:
            self.baseline = snapshot.memory
        self.partial |= snapshot.partial
        self.peak = max(self.peak or 0, snapshot.memory)
        self.count += 1
        if self.last is None:
            self.first = snapshot
        else:
            for identity, cpu in snapshot.cpu.items():
                previous = self.last.cpu.get(identity)
                if previous is not None and cpu >= previous:
                    self.cpu_seconds += cpu - previous
                elif previous is None and identity[1] >= self.last.wall_time:
                    # 在两次采样之间新建的子进程，其累计 CPU 均发生在任务期间。
                    self.cpu_seconds += cpu
                else:
                    self.partial = True
            if self.last.cpu.keys() - snapshot.cpu.keys():
                # 已退出的进程在最后一次采样之后的 CPU 无法回读。
                self.partial = True
        self.last = snapshot

    def result(self) -> dict:
        elapsed = self.last.timestamp - self.first.timestamp if self.count >= 2 else 0
        return {
            "status": "unavailable" if not self.count else "partial" if self.partial or not elapsed else "complete",
            "cpu_seconds": round(self.cpu_seconds, 3) if elapsed else None,
            "cpu_percent": round(100 * self.cpu_seconds / elapsed, 2) if elapsed else None,
            "memory_peak_mib": round(self.peak / _MIB, 2) if self.peak is not None else None,
            "memory_increase_peak_mib": round(max(0, self.peak - self.baseline) / _MIB, 2)
            if self.baseline is not None else None,
        }


def _local_url(url: str) -> bool:
    return urlsplit(url).hostname in {"localhost", "127.0.0.1", "::1"}


def _docker_socket() -> str | None:
    host = os.environ.get("DOCKER_HOST")
    if host:
        return host.removeprefix("unix://") if host.startswith("unix://") else None
    for path in (Path("/var/run/docker.sock"), Path.home() / ".docker/run/docker.sock"):
        try:
            if path.is_socket():
                return str(path)
        except OSError:
            continue
    return None


def _process_service(process) -> str | None:
    args = process.info.get("cmdline") or []
    if not args:
        return None
    executable = Path(args[0]).name.lower()
    if not executable.startswith("python") and executable not in {"uvicorn", "mineru-api"}:
        return None
    command = " ".join(args)
    if "app.main:app" in args or "mock_service.main:app" in args:
        if Path(process.cwd()).resolve() == _PROJECT_DIR:
            return "wiki" if "app.main:app" in args else "mock_service"
    if "mineru.cli.fast_api" in command or any(Path(arg).name == "mineru-api" for arg in args):
        if str(_PROJECT_DIR) in command or Path(process.cwd()).resolve() == _PROJECT_DIR:
            return "mineru"
    return None


def _process_snapshots(services: set[str], current_service: str) -> dict[str, Snapshot]:
    if psutil is None:
        return {}
    roots = {service: [] for service in services}
    roots[current_service].append(psutil.Process())
    discovery_failed = False
    try:
        for process in psutil.process_iter(["cmdline"]):
            try:
                service = _process_service(process)
                if service in roots:
                    roots[service].append(process)
            except (psutil.Error, OSError):
                continue
    except (psutil.Error, OSError):
        # 例如沙箱禁止枚举系统进程时，仍然保留当前进程的资源统计。
        discovery_failed = True
    snapshots = {}
    for service, processes in roots.items():
        members = {}
        partial = discovery_failed
        for process in processes:
            try:
                members[process.pid] = process
                members.update({child.pid: child for child in process.children(recursive=True)})
            except (psutil.Error, OSError):
                partial = True
                continue
        cpu = {}
        memory = 0
        for process in members.values():
            try:
                with process.oneshot():
                    times = process.cpu_times()
                    rss = process.memory_info().rss
                    identity = (str(process.pid), process.create_time())
                cpu[identity] = times.user + times.system
                memory += rss
            except (psutil.Error, OSError):
                partial = True
                continue
        if cpu:
            snapshots[service] = Snapshot(cpu, memory, partial=partial)
    return snapshots


def _container_snapshot(client: httpx.Client, name: str) -> Snapshot | None:
    try:
        response = client.get(f"/containers/{quote(name, safe='')}/stats", params={"stream": "false", "one-shot": "true"})
        response.raise_for_status()
        stats = response.json()
        cpu = stats["cpu_stats"]["cpu_usage"]["total_usage"] / 1e9
        memory = stats["memory_stats"]
        cache = memory["stats"].get("total_inactive_file", memory["stats"].get("inactive_file", 0))
        usage = memory["usage"]
        # 与 Docker CLI 一致，扣除可回收的文件缓存。
        return Snapshot({(stats["id"], 0): cpu}, usage - cache if 0 <= cache < usage else usage)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None


class ServiceResourceMonitor:
    def __init__(self, operation: str, current_service: str):
        settings = get_settings()
        self.current_service = current_service
        self.process_services = {current_service, "wiki"}
        if settings.mock_mode and _local_url(settings.aggregator_base_url):
            self.process_services.add("mock_service")
        expected = set(self.process_services)
        if operation == "parse" and settings.mock_parse_backend in {"hybrid", "mineru"}:
            expected.add("mineru")
            if _local_url(settings.mineru_base_url):
                self.process_services.add("mineru")
        self.containers = {}
        if operation in {"compile", "query"} and settings.milvus_uri:
            if _local_url(settings.milvus_uri) and settings.performance_milvus_containers:
                self.containers = {f"docker:{name}": name for name in settings.performance_milvus_containers}
                expected.update(self.containers)
            else:
                expected.add("milvus")
        self.series = {service: ResourceSeries() for service in sorted(expected)}
        socket = _docker_socket() if self.containers else None
        self.client = httpx.Client(base_url="http://localhost", transport=httpx.HTTPTransport(uds=socket),
                                   timeout=1.0) if socket else None
        self.executor = ThreadPoolExecutor(max_workers=len(self.containers)) if self.client else None
        self.baseline = None
        self.memory_peak = None
        self.memory_increase_peak = None

    def sample(self, *, initial: bool = False):
        futures = {service: self.executor.submit(_container_snapshot, self.client, name)
                   for service, name in self.containers.items()} if self.executor else {}
        snapshots = _process_snapshots(self.process_services, self.current_service)
        for service, future in futures.items():
            snapshot = future.result()
            if snapshot is not None:
                snapshots[service] = snapshot
        for service, series in self.series.items():
            series.observe(snapshots.get(service), initial=initial)
        memory = sum(snapshot.memory for snapshot in snapshots.values())
        if snapshots:
            # 同一轮采样的内存总和，避免把各服务不同时间的峰值直接相加。
            self.memory_peak = max(self.memory_peak or 0, memory)
            if initial:
                self.baseline = (snapshots.keys(), memory)
            if self.baseline and snapshots.keys() == self.baseline[0]:
                self.memory_increase_peak = max(self.memory_increase_peak or 0, memory - self.baseline[1])

    # 汇总当前采样器收集的进程数据，返回资源使用指标字典。
    def finish(self) -> dict:
        if self.executor:
            self.executor.shutdown()
        if self.client:
            self.client.close()
        services = {service: series.result() for service, series in self.series.items()}

        def total(key: str, digits: int) -> float | None:
            values = [stats[key] for stats in services.values() if stats[key] is not None]
            return round(sum(values), digits) if values else None

        return {
            "status": "unavailable" if self.memory_peak is None else
            "complete" if all(stats["status"] == "complete" for stats in services.values()) else "partial",
            "cpu_seconds": total("cpu_seconds", 3),
            "cpu_percent": total("cpu_percent", 2),
            "memory_peak_mib": round(self.memory_peak / _MIB, 2) if self.memory_peak is not None else None,
            "memory_increase_peak_mib": round(self.memory_increase_peak / _MIB, 2)
            if self.memory_increase_peak is not None else None,
            "services": services,
        }
