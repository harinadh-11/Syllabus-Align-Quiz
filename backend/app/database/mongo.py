from motor.motor_asyncio import AsyncIOMotorClient
from ..config import settings

client = AsyncIOMotorClient(settings.mongodb_url)
db = client[settings.mongodb_database]
materials = db["materials"]
extracted_contents = db["extracted_contents"]
extraction_jobs = db["extraction_jobs"]
