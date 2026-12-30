import asyncio
import threading

import pytest

import paloverde as pv
from paloverde.config import (
    BuildConfig,
    ExecConfig,
    current_build_config,
    current_exec_config,
)


def test_defaults_and_nesting() -> None:
    assert current_build_config() == BuildConfig(math_mode=pv.MathMode.Strict)
    assert current_exec_config() == ExecConfig(
        tile_size=(64, 64), threads=None, memory_limit=None
    )

    with pv.config(math_mode=pv.MathMode.Fast) as outer:
        assert outer.math_mode == pv.MathMode.Fast
        assert current_build_config() == outer

        with pv.config() as inner:
            assert inner == outer

        with pv.config(math_mode=pv.MathMode.Strict) as override:
            assert override.math_mode == pv.MathMode.Strict
            assert current_build_config() == override

        assert current_build_config() == outer

    assert current_build_config() == BuildConfig(math_mode=pv.MathMode.Strict)


def test_exec_config_merges_and_restores_on_exception() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with pv.exec_config(tile_size=(32, 32), threads=4) as outer:
            assert outer == ExecConfig(tile_size=(32, 32), threads=4, memory_limit=None)
            with pv.exec_config(memory_limit=1024) as inner:
                assert inner == ExecConfig(
                    tile_size=(32, 32), threads=4, memory_limit=1024
                )
                assert current_exec_config() == inner
                raise RuntimeError("boom")

    assert current_exec_config() == ExecConfig()


def test_exec_config_validation() -> None:
    with pytest.raises(ValueError, match="tile_size"):
        with pv.exec_config(tile_size=(0, 64)):
            pass

    with pytest.raises(ValueError, match="tile_size"):
        with pv.exec_config(tile_size=(64,)):  # ty: ignore[invalid-argument-type]
            pass

    with pytest.raises(ValueError, match="threads"):
        with pv.exec_config(threads=0):
            pass

    with pytest.raises(ValueError, match="memory_limit"):
        with pv.exec_config(memory_limit=-1):
            pass

    # String literals "strict" / "fast" normalize to MathMode enum values.
    with pv.config(math_mode="fast") as fast_str:
        assert fast_str.math_mode == pv.MathMode.Fast
    with pv.config(math_mode="strict") as strict_str:
        assert strict_str.math_mode == pv.MathMode.Strict

    # Invalid values/types fail eagerly when entering the context manager.
    with pytest.raises(ValueError, match="invalid math_mode"):
        with pv.config(math_mode="turbo"):  # ty: ignore[invalid-argument-type]
            pass

    with pytest.raises(TypeError, match="math_mode"):
        with pv.config(math_mode=123):  # ty: ignore[invalid-argument-type]
            pass

    with pytest.raises(TypeError, match="tile_size"):
        with pv.exec_config(tile_size=(32.5, 32.5)):  # ty: ignore[invalid-argument-type]
            pass

    with pytest.raises(TypeError, match="tile_size"):
        with pv.exec_config(tile_size=(True, 64)):
            pass

    with pytest.raises(TypeError, match="threads"):
        with pv.exec_config(threads=True):
            pass

    with pytest.raises(TypeError, match="memory_limit"):
        with pv.exec_config(memory_limit=1.5):  # ty: ignore[invalid-argument-type]
            pass


def test_exec_config_explicit_none_resets_nested_knobs() -> None:
    with pv.exec_config(tile_size=(32, 32), threads=4, memory_limit=1024) as outer:
        with pv.exec_config(threads=None, memory_limit=None) as inner:
            assert inner == ExecConfig(
                tile_size=(32, 32), threads=None, memory_limit=None
            )
            assert current_exec_config() == inner
        assert current_exec_config() == outer


def test_config_is_thread_isolated() -> None:
    barrier = threading.Barrier(2)
    observed: dict[str, BuildConfig] = {}

    def worker(name: str, mode: pv.MathMode) -> None:
        with pv.config(math_mode=mode):
            barrier.wait()
            observed[name] = current_build_config()

    t1 = threading.Thread(target=worker, args=("fast", pv.MathMode.Fast))
    t2 = threading.Thread(target=worker, args=("strict", pv.MathMode.Strict))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert observed["fast"].math_mode == pv.MathMode.Fast
    assert observed["strict"].math_mode == pv.MathMode.Strict
    assert current_build_config().math_mode == pv.MathMode.Strict


def test_config_is_asyncio_task_isolated() -> None:
    async def run() -> tuple[BuildConfig, BuildConfig]:
        ready = asyncio.Event()

        async def fast_task() -> BuildConfig:
            with pv.config(math_mode=pv.MathMode.Fast):
                ready.set()
                await asyncio.sleep(0)
                return current_build_config()

        async def strict_task() -> BuildConfig:
            await ready.wait()
            return current_build_config()

        return await asyncio.gather(fast_task(), strict_task())

    fast_cfg, strict_cfg = asyncio.run(run())
    assert fast_cfg.math_mode == pv.MathMode.Fast
    assert strict_cfg.math_mode == pv.MathMode.Strict
    assert current_build_config().math_mode == pv.MathMode.Strict
