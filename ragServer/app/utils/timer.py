import time
import logging
import functools
import asyncio

logger = logging.getLogger(__name__)

def timed(name=""):
    def decorator(func):
        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                start = time.perf_counter()
                result = await func(*args, **kwargs)
                duration = time.perf_counter() - start
                logger.info(f"{name or func.__name__} выполнен за {duration:.3f} сек")
                return result
        else:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                start = time.perf_counter()
                result = func(*args, **kwargs)
                duration = time.perf_counter() - start
                logger.info(f"{name or func.__name__} выполнен за {duration:.3f} сек")
                return result
        return wrapper
    return decorator
