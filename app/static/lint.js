(() => {
  const root = document.getElementById('lint');
  const scope = {userId: root.dataset.user, kbId: root.dataset.kb};
  const run = root.querySelector('#lint-run');
  const history = root.querySelector('#lint-history');
  function openReport(id) {
    const url = new URL(location.href);
    url.searchParams.set('reportId', id);
    location.assign(url);
  }
  history?.addEventListener('change', () => openReport(history.value));
  async function submit(path, payload, status, success) {
    const controls = root.querySelectorAll('button:enabled, select:enabled, input:enabled');
    controls.forEach(el => el.disabled = true);
    try {
      const response = await fetch(path, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({...scope, ...payload})
      });
      const data = await response.json();
      if (!response.ok) {
        status.textContent = typeof data.detail === 'string' ? data.detail : '请求失败，请刷新报告后重试。';
        return;
      }
      success(data);
    } catch {
      status.textContent = '未能获取操作结果，请刷新报告核对状态后再试。';
    } finally {
      controls.forEach(el => el.disabled = false);
    }
  }
  run.addEventListener('click', () => {
    const status = root.querySelector('#lint-status');
    status.textContent = '正在巡检整个知识库，请稍候…';
    submit('/wiki/lint', {enableSemantic: root.querySelector('#lint-semantic').checked},
      status, data => openReport(data.report_id));
  });
  root.querySelectorAll('form[data-proposal]').forEach(form => {
    form.addEventListener('submit', event => {
      event.preventDefault();
      const primary = form.elements.primary;
      if (!confirm('确认保留「' + primary.selectedOptions[0].textContent +
          '」并归档另一页？旧链接将跳转到保留页。')) return;
      const status = form.querySelector('[role=status]');
      status.textContent = '正在校验版本并合并…';
      submit('/wiki/lint/merge', {reportId: root.dataset.report, proposalId: form.dataset.proposal,
        primaryPageId: primary.value}, status, () => location.reload());
    });
  });
})();
