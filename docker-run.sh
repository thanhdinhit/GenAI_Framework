#!/bin/bash

# GenAI Framework Docker Management Script

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if .env file exists
check_env_file() {
    if [ ! -f .env ]; then
        print_warning ".env file not found. Creating from env.example..."
        cp env.example .env
        print_info "Please edit .env file with your API keys before running the application"
        return 1
    fi
    return 0
}

# Function to create necessary directories
create_directories() {
    print_info "Creating necessary directories..."
    mkdir -p data logs cache chroma_db embedding_cache faiss_indexes
    print_success "Directories created successfully"
}

# Function to build Docker image
build_image() {
    print_info "Building GenAI Framework Docker image..."
    docker build -t genai-framework:latest .
    print_success "Docker image built successfully"
}

# Function to start services
start_services() {
    print_info "Starting GenAI Framework services..."
    
    if ! check_env_file; then
        print_error "Please configure .env file first"
        exit 1
    fi
    
    create_directories
    
    # Start main services
    docker-compose up -d genai-app redis
    
    print_success "GenAI Framework started successfully!"
    print_info "API Server: http://localhost:8000"
    print_info "Swagger UI: http://localhost:8000/docs"
    print_info "Health Check: http://localhost:8000/health"
}

# Function to start development environment
start_dev() {
    print_info "Starting development environment with Jupyter..."
    
    if ! check_env_file; then
        print_error "Please configure .env file first"
        exit 1
    fi
    
    create_directories
    
    # Start with Jupyter
    docker-compose --profile development up -d
    
    print_success "Development environment started!"
    print_info "API Server: http://localhost:8000"
    print_info "Swagger UI: http://localhost:8000/docs"
    print_info "Jupyter Notebook: http://localhost:8888"
}

# Function to start with ChromaDB
start_with_chromadb() {
    print_info "Starting with external ChromaDB..."
    
    if ! check_env_file; then
        print_error "Please configure .env file first"
        exit 1
    fi
    
    create_directories
    
    # Start with ChromaDB
    docker-compose --profile chromadb up -d
    
    print_success "GenAI Framework with ChromaDB started!"
    print_info "API Server: http://localhost:8000"
    print_info "ChromaDB: http://localhost:8001"
}

# Function to stop services
stop_services() {
    print_info "Stopping GenAI Framework services..."
    docker-compose down
    print_success "Services stopped successfully"
}

# Function to view logs
view_logs() {
    print_info "Viewing logs for GenAI Framework..."
    docker-compose logs -f genai-app
}

# Function to restart services
restart_services() {
    print_info "Restarting GenAI Framework services..."
    docker-compose restart genai-app
    print_success "Services restarted successfully"
}

# Function to clean up
cleanup() {
    print_info "Cleaning up Docker resources..."
    docker-compose down -v --remove-orphans
    docker image prune -f
    print_success "Cleanup completed"
}

# Function to show status
show_status() {
    print_info "GenAI Framework Status:"
    docker-compose ps
}

# Function to run tests
run_tests() {
    print_info "Running tests in Docker container..."
    docker-compose exec genai-app python -m pytest tests/ -v
}

# Function to shell into container
shell() {
    print_info "Opening shell in GenAI Framework container..."
    docker-compose exec genai-app /bin/bash
}

# Function to show help
show_help() {
    echo "GenAI Framework Docker Management Script"
    echo ""
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  build           Build Docker image"
    echo "  start           Start GenAI Framework services"
    echo "  dev             Start development environment with Jupyter"
    echo "  chromadb        Start with external ChromaDB"
    echo "  stop            Stop all services"
    echo "  restart         Restart main application"
    echo "  logs            View application logs"
    echo "  status          Show services status"
    echo "  test            Run tests"
    echo "  shell           Open shell in container"
    echo "  cleanup         Clean up Docker resources"
    echo "  help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 build"
    echo "  $0 start"
    echo "  $0 dev"
    echo "  $0 logs"
}

# Main script logic
case "${1:-help}" in
    build)
        build_image
        ;;
    start)
        start_services
        ;;
    dev)
        start_dev
        ;;
    chromadb)
        start_with_chromadb
        ;;
    stop)
        stop_services
        ;;
    restart)
        restart_services
        ;;
    logs)
        view_logs
        ;;
    status)
        show_status
        ;;
    test)
        run_tests
        ;;
    shell)
        shell
        ;;
    cleanup)
        cleanup
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        print_error "Unknown command: $1"
        show_help
        exit 1
        ;;
esac
