# GenAI Framework - Docker Configuration

Hướng dẫn chạy GenAI Framework trên Docker với đầy đủ tính năng vector databases, embeddings, và Swagger API.

## 🚀 Quick Start

### 1. Chuẩn bị Environment

```bash
# Sao chép file environment template
cp env.example .env

# Chỉnh sửa .env với API keys của bạn
# OPENAI_API_KEY=your_openai_api_key
# ANTHROPIC_API_KEY=your_anthropic_api_key
```

### 2. Chạy với Docker Compose

#### Trên Linux/macOS:
```bash
# Cấp quyền thực thi
chmod +x docker-run.sh

# Build và start
./docker-run.sh build
./docker-run.sh start
```

#### Trên Windows PowerShell:
```powershell
# Build và start
.\docker-run.ps1 build
.\docker-run.ps1 start
```

### 3. Truy cập ứng dụng

- **Swagger UI**: http://localhost:8000/docs
- **API Health Check**: http://localhost:8000/health
- **ReDoc**: http://localhost:8000/redoc

## 📋 Available Commands

### Management Scripts

#### Linux/macOS (`docker-run.sh`):
```bash
./docker-run.sh build       # Build Docker image
./docker-run.sh start       # Start main services
./docker-run.sh dev         # Start with Jupyter Notebook
./docker-run.sh chromadb    # Start with external ChromaDB
./docker-run.sh stop        # Stop all services
./docker-run.sh restart     # Restart main application
./docker-run.sh logs        # View logs
./docker-run.sh status      # Show status
./docker-run.sh test        # Run tests
./docker-run.sh shell       # Open container shell
./docker-run.sh cleanup     # Clean up resources
```

#### Windows (`docker-run.ps1`):
```powershell
.\docker-run.ps1 build      # Build Docker image
.\docker-run.ps1 start      # Start main services
.\docker-run.ps1 dev        # Start with Jupyter Notebook
.\docker-run.ps1 chromadb   # Start with external ChromaDB
.\docker-run.ps1 stop       # Stop all services
.\docker-run.ps1 restart    # Restart main application
.\docker-run.ps1 logs       # View logs
.\docker-run.ps1 status     # Show status
.\docker-run.ps1 test       # Run tests
.\docker-run.ps1 shell      # Open container shell
.\docker-run.ps1 cleanup    # Clean up resources
```

## 🔧 Manual Docker Commands

### Build Image
```bash
docker build -t genai-framework:latest .
```

### Run Basic Setup
```bash
# Start main services
docker-compose up -d genai-app redis

# Check status
docker-compose ps

# View logs
docker-compose logs -f genai-app
```

### Development Environment
```bash
# Start with Jupyter Notebook
docker-compose --profile development up -d

# Access Jupyter: http://localhost:8888
```

### With External ChromaDB
```bash
# Start with ChromaDB service
docker-compose --profile chromadb up -d

# ChromaDB UI: http://localhost:8001
```

## 📁 Docker Volumes & Data Persistence

### Volume Mounts
```yaml
volumes:
  - ./data:/app/data                    # Application data
  - ./logs:/app/logs                    # Log files
  - ./cache:/app/cache                  # Cache storage
  - ./chroma_db:/app/chroma_db          # ChromaDB data
  - ./embedding_cache:/app/embedding_cache # Embedding cache
  - ./faiss_indexes:/app/faiss_indexes  # FAISS indexes
```

### Backup Data
```bash
# Create backup
tar -czf genai-backup-$(date +%Y%m%d).tar.gz data/ logs/ cache/ chroma_db/ embedding_cache/ faiss_indexes/

# Restore backup
tar -xzf genai-backup-20250101.tar.gz
```

## 🌐 Network Configuration

### Services
- **genai-app**: Main API server (port 8000)
- **redis**: Cache backend (port 6379)
- **jupyter**: Development environment (port 8888)
- **chromadb**: Vector database (port 8001)

### Network
```yaml
networks:
  genai-network:
    driver: bridge
```

## ⚙️ Environment Variables

### Required Variables
```bash
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

### Optional Configuration
```bash
# API Server
API_HOST=0.0.0.0
API_PORT=8000

# Vector Store
VECTOR_STORE_TYPE=faiss
CHROMA_PERSIST_DIRECTORY=./chroma_db

# Embeddings
EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_DIMENSION=384

# RAG
RAG_CHUNK_SIZE=1000
RAG_TOP_K_RETRIEVAL=5
```

## 🔍 Health Checks & Monitoring

### Health Endpoint
```bash
curl http://localhost:8000/health
```

### Docker Health Check
```bash
docker inspect genai-framework --format='{{.State.Health.Status}}'
```

### View Container Stats
```bash
docker stats genai-framework
```

## 🧪 Testing

### Run Tests in Container
```bash
# Using management script
./docker-run.sh test

# Manual command
docker-compose exec genai-app python -m pytest tests/ -v
```

### API Testing
```bash
# Test API endpoints
curl -X GET http://localhost:8000/health
curl -X POST http://localhost:8000/llm/complete \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello, AI!"}'
```

## 🛠️ Development

### Access Container Shell
```bash
# Using management script
./docker-run.sh shell

# Manual command
docker-compose exec genai-app /bin/bash
```

### Live Development
```bash
# Mount source code for development
docker-compose up -d
docker-compose exec genai-app /bin/bash

# Inside container
python api_server.py --reload
```

### Jupyter Development
```bash
# Start development environment
./docker-run.sh dev

# Access Jupyter at http://localhost:8888
# No token required (configured for development)
```

## 🚨 Troubleshooting

### Common Issues

#### Port Already in Use
```bash
# Check what's using port 8000
netstat -tulpn | grep 8000

# Stop conflicting services
docker-compose down
```

#### Permission Denied
```bash
# Linux/macOS: Fix permissions
sudo chown -R $USER:$USER data/ logs/ cache/

# Windows: Run PowerShell as Administrator
```

#### Out of Memory
```bash
# Increase Docker memory limit
# Docker Desktop: Settings > Resources > Memory

# Check container memory usage
docker stats genai-framework
```

#### API Keys Not Working
```bash
# Verify .env file
cat .env | grep API_KEY

# Restart container
docker-compose restart genai-app
```

### View Detailed Logs
```bash
# Application logs
docker-compose logs -f genai-app

# All services logs
docker-compose logs -f

# Specific timeframe
docker-compose logs --since="1h" genai-app
```

### Reset Everything
```bash
# Stop and remove all containers, networks, volumes
./docker-run.sh cleanup

# Remove all data (careful!)
rm -rf data/ logs/ cache/ chroma_db/ embedding_cache/ faiss_indexes/

# Start fresh
./docker-run.sh start
```

## 📚 Additional Resources

- **API Documentation**: http://localhost:8000/docs
- **Project Documentation**: [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)
- **Docker Compose Reference**: [docker-compose.yml](docker-compose.yml)
- **Environment Configuration**: [env.example](env.example)
