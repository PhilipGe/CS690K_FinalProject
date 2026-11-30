"""Collect rollouts in parallel threads in a single local process."""

from concurrent.futures import ThreadPoolExecutor

from .config import available_cpu_count
from .rollout import RolloutBatch, RolloutWorker


class LocalRolloutBackend:
    def __init__(self, config):
        self.config = config
        cpu_count = available_cpu_count()
        self.rollout_threads = min(config.num_envs, config.local_rollout_threads or cpu_count)
        self.learner_threads = config.local_learner_threads or cpu_count
        self._workers = []
        self._pool = None

    def start(self):
        print(
            f"Local rollout threads: {self.rollout_threads} for {self.config.num_envs} environments | "
            f"PyTorch learner threads: {self.learner_threads}",
            flush=True,
        )
        for index in range(self.config.num_envs):
            self._workers.append(RolloutWorker(self.config, index))
        if self.rollout_threads > 1:
            self._pool = ThreadPoolExecutor(max_workers=self.rollout_threads)

    def collect(self, policy):
        if self._pool is None:
            batches = [worker.collect(policy) for worker in self._workers]
        else:
            jobs = [self._pool.submit(worker.collect, policy) for worker in self._workers]
            batches = [job.result() for job in jobs]
        return RolloutBatch.join(batches)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for worker in self._workers:
            worker.close()
        self._workers.clear()
