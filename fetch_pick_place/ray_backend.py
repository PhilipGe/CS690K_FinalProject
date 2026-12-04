"""Collect grasp rollouts on Ray and run the PPO learner on the cluster."""

from pathlib import Path

from .rollout import RolloutBatch, RolloutWorker


class RayRolloutBackend:
    learner_threads = 1

    def __init__(self, config, worker_node_ids):
        if len(worker_node_ids) != config.num_envs:
            raise ValueError("Provide a Ray CPU slot for each rollout environment")
        self.config = config
        self.worker_node_ids = worker_node_ids
        self._workers = []

    def start(self):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        worker_type = ray.remote(num_cpus=1, num_gpus=0)(RolloutWorker)
        for index, node_id in enumerate(self.worker_node_ids):
            worker = worker_type.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
            ).remote(self.config, index)
            self._workers.append(worker)
        print(f"Waiting for {len(self._workers)} grasp rollout workers", flush=True)
        ray.get([worker.ready.remote() for worker in self._workers], timeout=120)
        print("Ray grasp rollout workers ready", flush=True)

    def collect(self, policy):
        import ray

        snapshot = ray.put(policy)
        results = [worker.collect.remote(snapshot) for worker in self._workers]
        return RolloutBatch.join(ray.get(results))

    def close(self):
        import ray

        for worker in self._workers:
            ray.kill(worker)
        self._workers.clear()


def ray_cpu_layout(nodes, num_workers):
    """Reserve a learner CPU on the largest node and spread the rollout workers."""
    nodes = sorted(
        (node for node in nodes if node["Alive"] and node["Resources"].get("CPU", 0) >= 1),
        key=lambda node: (-node["Resources"]["CPU"], node["NodeManagerAddress"]),
    )
    if not nodes:
        raise ValueError("Ray has no live nodes with CPU resources")

    learner = nodes[0]
    slots = {
        node["NodeID"]: int(node["Resources"]["CPU"]) - int(node is learner)
        for node in nodes
    }
    if sum(slots.values()) < num_workers:
        raise ValueError(f"Need {num_workers} Ray CPUs for rollouts plus one learner CPU")

    worker_node_ids = []
    while len(worker_node_ids) < num_workers:
        for node_id in slots:
            if slots[node_id] and len(worker_node_ids) < num_workers:
                worker_node_ids.append(node_id)
                slots[node_id] -= 1
    return learner, nodes, worker_node_ids


def train_ray_learner(config, worker_node_ids, policy_factory=None, critic_factory=None):
    from .trainer import PPOTrainer

    trainer = PPOTrainer(config, policy_factory=policy_factory, critic_factory=critic_factory)
    run = trainer.fit(RayRolloutBackend(config, worker_node_ids))
    agent, normalizer = run.agent, run.normalizer
    dimensions = (agent.obs_dim, agent.action_dim)
    stats = (normalizer.mean, normalizer.var, normalizer.count)
    return dimensions, agent.state_dict(), stats, run.logs


def train_on_ray(config, address, *, policy_factory=None, critic_factory=None):
    """Train on Ray and reconstruct the usual TrainingRun in the notebook."""
    try:
        import ray
    except ModuleNotFoundError as exc:
        if exc.name != "ray":
            raise
        raise ModuleNotFoundError('Ray training requires Ray. Install it with pip install "ray[client]".') from exc
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    if ray.is_initialized():
        raise RuntimeError("Disconnect the current Ray session before uploading the grasp project")

    # MuJoCo resolves XML includes and mesh paths within the uploaded assets tree.
    project_root = Path(__file__).resolve().parents[1]
    runtime_env = {
        "working_dir": str(project_root),
        "excludes": [
            "/.venv*/", "/venv/", "/.git", "**/__pycache__/",
            "**/.ipynb_checkpoints/", "*.ipynb", "*.mp4", "*.pt",
        ],
    }
    job = None
    try:
        ray.init(address=address, runtime_env=runtime_env)
        learner, nodes, worker_node_ids = ray_cpu_layout(ray.nodes(), config.num_envs)
        print(f"Learner (CPU): {learner['NodeManagerAddress']}")
        for node in nodes:
            count = worker_node_ids.count(node["NodeID"])
            if count:
                print(f"Rollout workers on {node['NodeManagerAddress']}: {count}")

        ray_learner = ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(train_ray_learner)
        job = ray_learner.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=learner["NodeID"], soft=False
            ),
        ).remote(config, worker_node_ids, policy_factory, critic_factory)
        dimensions, weights, stats, logs = ray.get(job)

        from .policy import RunningMeanStd
        from .trainer import PPOTrainer, TrainingRun

        trainer = PPOTrainer(config, policy_factory=policy_factory, critic_factory=critic_factory)
        agent = trainer.build_agent(*dimensions)
        agent.load_state_dict(weights)
        normalizer = RunningMeanStd(dimensions[0])
        normalizer.mean, normalizer.var, normalizer.count = stats
        return TrainingRun(config, agent.eval(), normalizer, logs)
    except KeyboardInterrupt:
        if job is not None:
            ray.cancel(job, force=True, recursive=True)
        raise
    finally:
        ray.shutdown()
