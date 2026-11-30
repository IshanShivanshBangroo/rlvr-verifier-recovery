// Execute through the authenticated Cloudflare connector after replacing __TASKS__.
// Each task binds one frozen question to one enrolled model and exact input body.
async () => {
  const tasks = __TASKS__;
  const output = new Array(tasks.length);
  let next = 0;
  async function worker() {
    for (;;) {
      const index = next++;
      if (index >= tasks.length) return;
      const task = tasks[index];
      const started_at = new Date().toISOString();
      try {
        const response = await cloudflare.request({
          method: 'POST', path: '/accounts/' + accountId + '/ai/run/' + task.model,
          body: task.input
        });
        output[index] = { ...task, started_at, finished_at: new Date().toISOString(), response };
      } catch (error) {
        output[index] = { ...task, started_at, finished_at: new Date().toISOString(), error: String(error) };
      }
    }
  }
  await Promise.all(Array.from({length: 5}, worker));
  return output;
}
