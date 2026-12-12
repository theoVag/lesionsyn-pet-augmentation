import runpy
import os
import sys

def run_module_direct(module: str, module_args: list[str], env_overrides: dict | None = None):
    """
    Execute a Python module in-process, mimicking `python -m <module> <args>`.
    Execute the module as `__main__` with the supplied command-line arguments.
    """
    # Prepare env (keep your OMP tweak)
    backup_env = os.environ.copy()
    os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "1")
    if env_overrides:
        os.environ.update(env_overrides)

    # Prepare argv
    argv_backup = sys.argv[:]
    sys.argv = [module] + list(module_args)

    try:
        return runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = argv_backup
        os.environ.clear()
        os.environ.update(backup_env)
