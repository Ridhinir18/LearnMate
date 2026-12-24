import os
import uvicorn
from dotenv import load_dotenv

load_dotenv()

from app import app as application

port_text = os.getenv("APP_PORT", "8000")

if __name__ == "__main__":
    try:
        port = int(port_text)
    except ValueError:
        port = 8000

    uvicorn.run(application, host="0.0.0.0", port=port)
