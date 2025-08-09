# GemStone Expert RAG System - Claude Assistant Guide

## Project Overview
GemStone Expert is an enterprise-grade Retrieval-Augmented Generation (RAG) system specialized in gemstone knowledge and consultation. Built with LangChain and OpenAI, it provides intelligent Q&A services for gemstone-related queries.

## Quick Start Commands

### Testing the System

#### First Time Setup
```bash
# Install E2E test dependencies
install_e2e_deps.bat  # Windows
# or
pip install psutil>=5.9.0

# Setup test environment (optional)
python setup_e2e_tests.py
```

#### Running Tests
```bash
# Run all test suites (traditional + end-to-end)
python run_tests.py

# Run only traditional tests
python run_tests.py --test-type legacy

# Run only end-to-end tests
python run_tests.py --test-type e2e

# Run end-to-end tests directly
python run_e2e_tests.py

# Quick end-to-end tests (skip performance benchmarks)
python run_e2e_tests.py --quick

# Test specific E2E modules
python run_e2e_tests.py --modules data_processing rag_functionality

# Windows batch file for E2E tests (includes environment setup)
run_e2e_tests.bat

# Traditional batch tests
run_tests.bat

# Test specific components
python examples/web_scraper_usage.py
```

#### Troubleshooting Tests
If you encounter import errors:
1. Run `python setup_e2e_tests.py` to check environment
2. Install missing dependencies: `pip install psutil numpy pytest pandas`
3. Tests will use mock implementations if dependencies are missing

### Running the Application
```bash
# Start Streamlit web interface
streamlit run src/ui/streamlit_app.py

# Alternative UI launch
python -m src.ui.streamlit_app
```

### Development Commands
```bash
# Install dependencies
pip install -r requirements.txt

# Format code
black src/ tests/

# Type checking
mypy src/

# Run specific tests
pytest tests/test_core.py
```

### Docker Deployment
```bash
# Quick deployment
docker-compose up -d

# Build custom image
docker build -t gemstone-rag .
docker run -p 8501:8501 gemstone-rag
```

## Project Structure

```
gemstone_rag/
├── src/
│   ├── core/                  # RAG engine, query processing
│   ├── data/                  # Document processing, web scraping
│   ├── retrieval/             # Vector store, hybrid retrieval
│   ├── evaluation/            # Metrics, evaluation framework
│   └── ui/                    # Streamlit application
├── config/                    # YAML configuration files
├── tests/                     # Comprehensive test suite
├── data/                      # Raw data, processed docs, vector DB
├── docs/                      # API reference, architecture docs
└── examples/                  # Usage examples
```

## Key Components

### Core RAG Engine (`src/core/`)
- `rag_engine.py`: Main RAG processing logic
- `query_processor.py`: Query analysis and processing
- `rag_pipeline.py`: End-to-end RAG pipeline

### Data Processing (`src/data/`)
- `document_processor.py`: Multi-format document handling
- `web_scraper.py`: Web content extraction
- `data_loader.py`: Data loading utilities
- `embedding_generator.py`: Vector embeddings

### Retrieval System (`src/retrieval/`)
- `hybrid_retriever.py`: Combined vector + keyword search
- `chroma_retriever.py`: ChromaDB integration
- `vector_store.py`: Vector database operations

### User Interface (`src/ui/`)
- `streamlit_app.py`: Main web application
- `components.py`: UI components and utilities

## Configuration

### Main Config (`config/config.yaml`)
- LLM settings: OpenAI GPT-3.5-turbo, temperature 0.1
- Embeddings: text-embedding-ada-002
- Vector store: ChromaDB with cosine similarity
- Hybrid retrieval: 70% vector, 30% keyword weighting
- Document processing: 1000 char chunks, 200 char overlap

### Environment Setup
Required environment variables:
- `OPENAI_API_KEY`: OpenAI API authentication

## Testing Framework

The system includes comprehensive testing:

### Test Categories
1. **Data Validation**: Checks test data completeness
2. **Document Processing**: Tests file parsing and chunking
3. **Vectorization**: Validates embedding generation
4. **RAG Pipeline**: End-to-end query processing

### Test Execution
- Run `python run_tests.py` for full test suite
- Generates detailed JSON report in `test_report.json`
- Includes performance metrics and recommendations

## Current Implementation Status

### ✅ Completed Features
- Modular RAG architecture
- Streamlit web interface with chat functionality
- Document upload and processing
- Comprehensive test framework
- Configuration management
- Mock components for development

### 🔄 Integration Ready
- ChromaDB vector storage
- Multi-format document processing
- Hybrid retrieval strategy
- Performance evaluation metrics

### ⚠️ Requires Setup
- OpenAI API key configuration
- Real LLM/embedding model integration
- Production database setup

## Usage Examples

### Basic RAG Query
```python
from src.core.rag_engine import RAGEngine

# Initialize engine
rag = RAGEngine()

# Load documents
rag.load_documents("data/raw/")

# Query
response = rag.query("什麼是翡翠的分級標準？")
print(response.answer)
```

### Web Interface
1. Start: `streamlit run src/ui/streamlit_app.py`
2. Access: `http://localhost:8501`
3. Upload gemstone documents
4. Ask questions in chat interface
5. View document management and analytics

## Development Notes

### Code Standards
- Python 3.9+ required
- Black formatting enforced
- Type hints with mypy
- Comprehensive docstrings

### Architecture Patterns
- Dependency injection for components
- Factory pattern for model initialization
- Strategy pattern for retrieval methods
- Observer pattern for evaluation metrics

### Performance Considerations
- Async processing for large documents
- Caching for frequent queries
- Batch embedding generation
- Memory-efficient chunking strategies

## Troubleshooting

### Common Issues
1. **Import errors**: Run `fix_imports.bat` or check Python path
2. **Missing dependencies**: Verify `requirements.txt` installation
3. **API failures**: Check OpenAI API key setup
4. **Memory issues**: Reduce chunk size in config

### Debug Commands
```bash
# Check system status
python -c "from src.core.rag_engine import RAGEngine; print('Import successful')"

# Validate configuration
python -m src.core.query_processor --validate-config

# Test data loading
python examples/web_scraper_usage.py
```