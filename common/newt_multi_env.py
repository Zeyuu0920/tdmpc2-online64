"""Small vector runner matching NEWT's one-fixed-slot-per-task semantics."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor


class ConcurrentMultiEnv:
    """Run independent environment slots concurrently behind a batched API.

    The call remains synchronous at the learner boundary: every slot advances
    exactly once before ``step`` returns.  This is the collection semantics
    used by NEWT, and prevents faster environments from producing extra data.
    """

    def __init__(self, envs, *, num_workers=None):
        self.envs = tuple(envs)
        if not self.envs:
            raise ValueError("ConcurrentMultiEnv requires at least one environment.")
        workers = len(self.envs) if num_workers is None else int(num_workers)
        if workers < 1:
            raise ValueError("num_workers must be positive.")
        self._executor = ThreadPoolExecutor(
            max_workers=min(workers, len(self.envs)),
            thread_name_prefix="newt-env",
        )

    def _map(self, function, values):
        futures = [self._executor.submit(function, env, value) for env, value in zip(self.envs, values)]
        return [future.result() for future in futures]

    def reset(self):
        return self._map(lambda env, _unused: env.reset(), [None] * len(self.envs))

    def reset_done(self, done):
        if len(done) != len(self.envs):
            raise ValueError("done mask length must equal the number of environments.")
        futures = {
            i: self._executor.submit(self.envs[i].reset)
            for i, should_reset in enumerate(done)
            if should_reset
        }
        return {i: future.result() for i, future in futures.items()}

    def step(self, actions):
        if len(actions) != len(self.envs):
            raise ValueError("action batch length must equal the number of environments.")
        return self._map(lambda env, action: env.step(action), actions)

    def close(self):
        self._executor.shutdown(wait=True)
        for env in self.envs:
            close = getattr(env, "close", None)
            if close is not None:
                try:
                    close()
                except AttributeError as error:
                    # Gymnasium's generic Wrapper.close() delegates to the
                    # wrapped object. TD-MPC2's DMControlWrapper has no close
                    # method, so cleanup must tolerate that exact case.
                    if "has no attribute 'close'" not in str(error):
                        raise
