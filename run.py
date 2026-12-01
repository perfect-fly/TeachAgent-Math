"""启动 API 服务。

本地：python run.py
云端：HOST=0.0.0.0 PORT=6006 python run.py
"""
import os

import uvicorn

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api.main:app", host=host, port=port, reload=False)
