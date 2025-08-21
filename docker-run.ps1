# GenAI Framework Docker Management Script for Windows PowerShell

param(
    [Parameter(Position=0)]
    [string]$Command = "help"
)

# Function to print colored output
function Write-Info {
    param([string]$Message)
    Write-Host "[INFO] $Message" -ForegroundColor Blue
}

function Write-Success {
    param([string]$Message)
    Write-Host "[SUCCESS] $Message" -ForegroundColor Green
}

function Write-Warning {
    param([string]$Message)
    Write-Host "[WARNING] $Message" -ForegroundColor Yellow
}

function Write-Error {
    param([string]$Message)
    Write-Host "[ERROR] $Message" -ForegroundColor Red
}

# Function to check if .env file exists
function Test-EnvFile {
    if (-not (Test-Path ".env")) {
        Write-Warning ".env file not found. Creating from env.example..."
        Copy-Item "env.example" ".env"
        Write-Info "Please edit .env file with your API keys before running the application"
        return $false
    }
    return $true
}

# Function to create necessary directories
function New-Directories {
    Write-Info "Creating necessary directories..."
    $directories = @("data", "logs", "cache", "chroma_db", "embedding_cache", "faiss_indexes")
    foreach ($dir in $directories) {
        if (-not (Test-Path $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
    }
    Write-Success "Directories created successfully"
}

# Function to build Docker image
function Build-Image {
    Write-Info "Building GenAI Framework Docker image..."
    docker build -t genai-framework:latest .
    if ($LASTEXITCODE -eq 0) {
        Write-Success "Docker image built successfully"
    } else {
        Write-Error "Failed to build Docker image"
        exit 1
    }
}

# Function to start services
function Start-Services {
    Write-Info "Starting GenAI Framework services..."
    
    if (-not (Test-EnvFile)) {
        Write-Error "Please configure .env file first"
        exit 1
    }
    
    New-Directories
    
    # Start main services
    docker-compose up -d genai-app redis
    
    if ($LASTEXITCODE -eq 0) {
        Write-Success "GenAI Framework started successfully!"
        Write-Info "API Server: http://localhost:8000"
        Write-Info "Swagger UI: http://localhost:8000/docs"
        Write-Info "Health Check: http://localhost:8000/health"
    } else {
        Write-Error "Failed to start services"
        exit 1
    }
}

# Function to start development environment
function Start-Dev {
    Write-Info "Starting development environment with Jupyter..."
    
    if (-not (Test-EnvFile)) {
        Write-Error "Please configure .env file first"
        exit 1
    }
    
    New-Directories
    
    # Start with Jupyter
    docker-compose --profile development up -d
    
    if ($LASTEXITCODE -eq 0) {
        Write-Success "Development environment started!"
        Write-Info "API Server: http://localhost:8000"
        Write-Info "Swagger UI: http://localhost:8000/docs"
        Write-Info "Jupyter Notebook: http://localhost:8888"
    } else {
        Write-Error "Failed to start development environment"
        exit 1
    }
}

# Function to start with ChromaDB
function Start-WithChromaDB {
    Write-Info "Starting with external ChromaDB..."
    
    if (-not (Test-EnvFile)) {
        Write-Error "Please configure .env file first"
        exit 1
    }
    
    New-Directories
    
    # Start with ChromaDB
    docker-compose --profile chromadb up -d
    
    if ($LASTEXITCODE -eq 0) {
        Write-Success "GenAI Framework with ChromaDB started!"
        Write-Info "API Server: http://localhost:8000"
        Write-Info "ChromaDB: http://localhost:8001"
    } else {
        Write-Error "Failed to start services with ChromaDB"
        exit 1
    }
}

# Function to stop services
function Stop-Services {
    Write-Info "Stopping GenAI Framework services..."
    docker-compose down
    if ($LASTEXITCODE -eq 0) {
        Write-Success "Services stopped successfully"
    }
}

# Function to view logs
function Show-Logs {
    Write-Info "Viewing logs for GenAI Framework..."
    docker-compose logs -f genai-app
}

# Function to restart services
function Restart-Services {
    Write-Info "Restarting GenAI Framework services..."
    docker-compose restart genai-app
    if ($LASTEXITCODE -eq 0) {
        Write-Success "Services restarted successfully"
    }
}

# Function to clean up
function Remove-All {
    Write-Info "Cleaning up Docker resources..."
    docker-compose down -v --remove-orphans
    docker image prune -f
    Write-Success "Cleanup completed"
}

# Function to show status
function Show-Status {
    Write-Info "GenAI Framework Status:"
    docker-compose ps
}

# Function to run tests
function Start-Tests {
    Write-Info "Running tests in Docker container..."
    docker-compose exec genai-app python -m pytest tests/ -v
}

# Function to shell into container
function Enter-Shell {
    Write-Info "Opening shell in GenAI Framework container..."
    docker-compose exec genai-app /bin/bash
}

# Function to show help
function Show-Help {
    Write-Host "GenAI Framework Docker Management Script for Windows" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Usage: .\docker-run.ps1 [COMMAND]" -ForegroundColor White
    Write-Host ""
    Write-Host "Commands:" -ForegroundColor White
    Write-Host "  build           Build Docker image" -ForegroundColor Gray
    Write-Host "  start           Start GenAI Framework services" -ForegroundColor Gray
    Write-Host "  dev             Start development environment with Jupyter" -ForegroundColor Gray
    Write-Host "  chromadb        Start with external ChromaDB" -ForegroundColor Gray
    Write-Host "  stop            Stop all services" -ForegroundColor Gray
    Write-Host "  restart         Restart main application" -ForegroundColor Gray
    Write-Host "  logs            View application logs" -ForegroundColor Gray
    Write-Host "  status          Show services status" -ForegroundColor Gray
    Write-Host "  test            Run tests" -ForegroundColor Gray
    Write-Host "  shell           Open shell in container" -ForegroundColor Gray
    Write-Host "  cleanup         Clean up Docker resources" -ForegroundColor Gray
    Write-Host "  help            Show this help message" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Examples:" -ForegroundColor White
    Write-Host "  .\docker-run.ps1 build" -ForegroundColor Gray
    Write-Host "  .\docker-run.ps1 start" -ForegroundColor Gray
    Write-Host "  .\docker-run.ps1 dev" -ForegroundColor Gray
    Write-Host "  .\docker-run.ps1 logs" -ForegroundColor Gray
}

# Main script logic
switch ($Command.ToLower()) {
    "build" { Build-Image }
    "start" { Start-Services }
    "dev" { Start-Dev }
    "chromadb" { Start-WithChromaDB }
    "stop" { Stop-Services }
    "restart" { Restart-Services }
    "logs" { Show-Logs }
    "status" { Show-Status }
    "test" { Start-Tests }
    "shell" { Enter-Shell }
    "cleanup" { Remove-All }
    "help" { Show-Help }
    default { 
        Write-Error "Unknown command: $Command"
        Show-Help
        exit 1
    }
}
