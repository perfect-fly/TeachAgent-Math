"""项目配置：路径、模型、检索参数。"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# 读取 .env（若已安装 python-dotenv）
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except Exception:
    pass

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "eval"


def _clean(v):
    """去掉环境变量值两端空白和引号（.env 里可能写成 KEY="值"）。"""
    return (v or "").strip().strip('"').strip("'")


# 向量库：优先用环境变量 CHROMA_DIR，但目录不存在就回退到本地 data/processed/chroma
_chroma_env = _clean(os.getenv("CHROMA_DIR"))
CHROMA_DIR = Path(_chroma_env) if (_chroma_env and Path(_chroma_env).exists()) else (PROCESSED_DIR / "chroma")
COLLECTION_NAME = "math_docs"

# Embedding
EMBEDDING_MODEL = _clean(os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"))
EMBEDDING_DEVICE = _clean(os.getenv("EMBEDDING_DEVICE", "cpu"))
EMBEDDING_PRECISION = _clean(os.getenv("EMBEDDING_PRECISION", "float32"))

# 分块
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# 检索
TOP_K = int(os.getenv("TOP_K", "5"))

# LLM（DeepSeek）
DEEPSEEK_API_KEY = _clean(os.getenv("DEEPSEEK_API_KEY", ""))
DEEPSEEK_BASE_URL = _clean(os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
DEEPSEEK_MODEL = _clean(os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
GENERATION_TIMEOUT = float(os.getenv("GENERATION_TIMEOUT", "120"))

# 独立 Judge（智谱 GLM，OpenAI 兼容接口）
GLM_API_KEY = _clean(os.getenv("GLM_API_KEY", ""))
GLM_BASE_URL = _clean(os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"))
GLM_MODEL = _clean(os.getenv("GLM_MODEL", "glm-4-flash"))
