"""RQ worker — executes pipeline runs pulled from the Redis queue.
Started by docker-compose as its own service so long training jobs
never block the API."""
from redis import Redis
from rq import Worker, Queue
from . import config, db

if __name__ == "__main__":
    db.init_db()
    conn = Redis.from_url(config.REDIS_URL or "redis://localhost:6379/0")
    Worker([Queue("autoagent", connection=conn)], connection=conn).work()
