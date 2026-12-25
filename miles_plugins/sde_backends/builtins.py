"""Built-in SDE step backend class-path registrations (zero heavy imports)."""


def register(registry) -> None:
    registry.register("sde", "miles.backends.fsdp_utils.sde_step_backend.FlowSdeStepBackend")
    registry.register("cps", "miles.backends.fsdp_utils.sde_step_backend.CpsSdeStepBackend")
