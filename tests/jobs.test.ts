import { test } from 'node:test';
import assert from 'node:assert/strict';
import { JobQueue, JobCancelledError } from '../server/jobs';

const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

test('jobs run FIFO with concurrency 1', async () => {
  const queue = new JobQueue({ concurrency: 1 });
  const order: string[] = [];

  const jobs = [1, 2, 3].map(n =>
    queue.enqueue({ file_name: `file${n}.pdf` }, async () => {
      order.push(`start${n}`);
      await wait(10);
      order.push(`end${n}`);
      return n;
    })
  );

  const results = await Promise.all(jobs.map(job => job.done));
  assert.deepEqual(results, [1, 2, 3]);
  assert.deepEqual(order, ['start1', 'end1', 'start2', 'end2', 'start3', 'end3']);
});

test('concurrency 2 overlaps two jobs, never three', async () => {
  const queue = new JobQueue({ concurrency: 2 });
  let running = 0;
  let peak = 0;

  const jobs = [1, 2, 3, 4].map(n =>
    queue.enqueue({ file_name: `file${n}.pdf` }, async () => {
      running += 1;
      peak = Math.max(peak, running);
      await wait(15);
      running -= 1;
      return n;
    })
  );

  await Promise.all(jobs.map(job => job.done));
  assert.equal(peak, 2);
});

test('stages update and progress never goes backwards', async () => {
  const queue = new JobQueue({ concurrency: 1 });
  const seen: number[] = [];
  let detailDuringUnderstanding = '';

  const job = queue.enqueue({ file_name: 'a.pdf' }, async ctx => {
    ctx.stage('saving');
    seen.push(queue.get(ctx.jobId)!.progress);

    ctx.stage('extracting', 'Reading the PDF text layer');
    seen.push(queue.get(ctx.jobId)!.progress);

    ctx.progress(20); // below the extracting floor: must not move backwards
    seen.push(queue.get(ctx.jobId)!.progress);

    ctx.stage('understanding', 'Extracting fields');
    detailDuringUnderstanding = queue.get(ctx.jobId)!.detail || '';
    seen.push(queue.get(ctx.jobId)!.progress);

    ctx.stage('indexing');
    seen.push(queue.get(ctx.jobId)!.progress);
    return { status: 'success' };
  });

  await job.done;

  assert.deepEqual(seen, [15, 30, 30, 75, 90]);
  assert.ok(seen.every((value, index) => index === 0 || value >= seen[index - 1]));
  assert.equal(detailDuringUnderstanding, 'Extracting fields');
  assert.equal(queue.get(job.job_id)!.stage, 'completed');
  assert.equal(queue.get(job.job_id)!.progress, 100);
});

test('cancelling a queued job is immediate', async () => {
  const queue = new JobQueue({ concurrency: 1 });
  let release!: () => void;
  const blocked = new Promise<void>(resolve => {
    release = resolve;
  });

  const first = queue.enqueue({ file_name: 'a.pdf' }, async () => {
    await blocked;
    return 'a';
  });
  const second = queue.enqueue({ file_name: 'b.pdf' }, async () => 'b');

  assert.equal(queue.cancel(second.job_id), 'cancelled');
  assert.equal(queue.get(second.job_id)!.stage, 'cancelled');
  await assert.rejects(second.done, JobCancelledError);

  release();
  assert.equal(await first.done, 'a');
});

test('cancelling a running job stops at the next safe point', async () => {
  const queue = new JobQueue({ concurrency: 1 });
  let started!: () => void;
  const running = new Promise<void>(resolve => {
    started = resolve;
  });

  const job = queue.enqueue({ file_name: 'a.pdf' }, async ctx => {
    started();
    for (let i = 0; i < 200; i++) {
      ctx.throwIfCancelled();
      await wait(5);
    }
    return 'finished';
  });

  await running;
  assert.equal(queue.cancel(job.job_id), 'cancelling');
  await assert.rejects(job.done, JobCancelledError);
  assert.equal(queue.get(job.job_id)!.stage, 'cancelled');
  assert.equal(queue.activeCount(), 0);
});

test('a failure is captured on the job, not thrown at the caller', async () => {
  const queue = new JobQueue({ concurrency: 1 });
  const job = queue.enqueue({ file_name: 'a.pdf' }, async () => {
    throw new Error('ocr exploded');
  });

  await assert.rejects(job.done, /ocr exploded/);
  const snapshot = queue.get(job.job_id)!;
  assert.equal(snapshot.stage, 'failed');
  assert.equal(snapshot.status, 'failed');
  assert.equal(snapshot.error, 'ocr exploded');
});

test('finished jobs are pruned to the retain limit', async () => {
  const queue = new JobQueue({ concurrency: 1, retain: 3 });
  for (let i = 0; i < 6; i++) {
    await queue.enqueue({ file_name: `file${i}.pdf` }, async () => i).done;
  }
  assert.equal(queue.list().length, 3);
});

test('done resolves with the task result and exposes its document', async () => {
  const queue = new JobQueue({ concurrency: 1 });
  const job = queue.enqueue({ file_name: 'a.pdf' }, async () => ({
    status: 'success',
    document: { id: 7, file_name: 'a.pdf' }
  }));

  const result = await job.done;
  assert.equal(result.document.id, 7);
  const snapshot = queue.get(job.job_id)!;
  assert.equal(snapshot.document_id, 7);
  assert.equal(snapshot.document?.file_name, 'a.pdf');
});

test('an un-awaited failing job raises no unhandledRejection', async () => {
  const events: unknown[] = [];
  const onUnhandled = (reason: unknown) => events.push(reason);
  process.on('unhandledRejection', onUnhandled);

  const queue = new JobQueue({ concurrency: 1 });
  queue.enqueue({ file_name: 'a.pdf' }, async () => {
    throw new Error('nobody awaits this job');
  });

  await wait(60);
  process.off('unhandledRejection', onUnhandled);
  assert.deepEqual(events, []);
});

test('cancel results are reported honestly for every state', async () => {
  const queue = new JobQueue({ concurrency: 1 });
  assert.equal(queue.cancel('missing'), 'not_found');

  const job = queue.enqueue({ file_name: 'a.pdf' }, async () => 'done');
  await job.done;
  assert.equal(queue.cancel(job.job_id), 'finished');
});
