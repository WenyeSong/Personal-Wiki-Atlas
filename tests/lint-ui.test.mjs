import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const script = fs.readFileSync(new URL('../app/static/lint.js', import.meta.url), 'utf8');

function setup(confirm, ok) {
  const calls = [];
  const element = () => ({
    addEventListener(name, fn) { this[name] = fn; },
    disabled: false
  });
  const run = element(), history = element(), status = element();
  const form = {
    ...element(), dataset: {proposal: 'p'}, querySelector: () => status,
    elements: {primary: {value: 'chosen', selectedOptions: [{textContent: '主页面'}]}}
  };
  const root = {
    dataset: {user: 'user', kb: 'kb', report: 'report'},
    querySelector: key => ({
      '#lint-run': run, '#lint-history': history, '#lint-status': status,
      '#lint-semantic': {checked: true}
    })[key],
    querySelectorAll: key => key.startsWith('form') ? [form] : [run, history]
  };
  vm.runInNewContext(script, {
    document: {getElementById: () => root}, confirm, URL,
    location: {href: 'http://wiki/wiki/lint?userId=user&kbId=kb',
      reload: () => calls.push('refresh'), assign: url => calls.push(url.href)},
    fetch: async (url, options) => {
      assert.equal(run.disabled, true);
      calls.push([url, options.method, JSON.parse(options.body)]);
      return {ok, json: async () => ({report_id: 'new', detail: '页面已变更'})};
    }
  });
  return {run, status, calls, submit: () => form.submit({preventDefault() {}})};
}

test('取消合并不发送请求', () => {
  const ui = setup(() => false, true);
  ui.submit();
  assert.deepEqual(ui.calls, []);
});

test('合并使用确认的主页面，冲突时保留提示，成功后重新读取报告', async () => {
  for (const ok of [false, true]) {
    const ui = setup(() => true, ok);
    ui.submit();
    await new Promise(setImmediate);
    assert.deepEqual(ui.calls[0], ['/wiki/lint/merge', 'POST', {
      userId: 'user', kbId: 'kb', reportId: 'report', proposalId: 'p', primaryPageId: 'chosen'
    }]);
    if (ok) assert.equal(ui.calls[1], 'refresh');
    else {
      assert.equal(ui.calls.length, 1);
      assert.equal(ui.status.textContent, '页面已变更');
    }
    assert.equal(ui.run.disabled, false);
  }
});

test('运行全量巡检后打开当前库的新报告', async () => {
  const ui = setup(() => false, true);
  ui.run.click();
  await new Promise(setImmediate);
  assert.deepEqual(ui.calls, [
    ['/wiki/lint', 'POST', {userId: 'user', kbId: 'kb', enableSemantic: true}],
    'http://wiki/wiki/lint?userId=user&kbId=kb&reportId=new'
  ]);
});
