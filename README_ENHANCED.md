# SmartSQL - Enhanced Data Analysis Platform

## 🔬 Overview

SmartSQL is a comprehensive data analysis platform that combines natural language processing, automated schema inference, and advanced visualization capabilities. It's specifically designed to handle clinical trial data analysis while supporting general data analysis workflows.

## ✨ Key Features

### 1. Natural Language Query Processing
- **Plain English to SQL/Python**: Convert natural language questions into executable code
- **Clinical Trial Context**: Specialized understanding of clinical trial terminology
- **Intent Recognition**: Advanced parsing of user queries with confidence scoring
- **Multi-language Support**: Handles SQL and Python code generation

### 2. Enhanced Data Ingestion
- **Multiple Formats**: Support for CSV, RDS, and SAS7BDAT files
- **Automated Processing**: Intelligent file type detection and processing
- **Data Quality Assessment**: Real-time data quality scoring and issue detection
- **Memory Optimization**: Efficient handling of large datasets

### 3. Automated Schema Inference
- **Data Type Detection**: Advanced inference of data types including clinical-specific types
- **Relationship Discovery**: Automatic detection of table relationships and foreign keys
- **Clinical Context Recognition**: Identification of clinical trial data elements
- **Data Quality Metrics**: Comprehensive assessment of data completeness and consistency

### 4. Query Execution & Visualization
- **Interactive Charts**: Plotly-based interactive visualizations
- **Clinical-Specific Charts**: Kaplan-Meier plots, forest plots, adverse event matrices
- **Auto-Recommendation**: Intelligent chart type selection based on data characteristics
- **Dashboard Creation**: Multi-panel dashboard generation

### 5. Advanced UI/UX
- **Streamlit Interface**: Modern, responsive web interface
- **Real-time Processing**: Live query execution and result display
- **Conversation History**: Persistent chat history with context
- **Export Capabilities**: Download results and visualizations

## 🚀 Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd smartsql
```

2. **Install dependencies**:
```bash
pip install -r requirements_win.txt
```

3. **Configure API keys**:
Edit `config.py` and add your OpenAI API key:
```python
OPENAI_API_KEY = "your-api-key-here"
```

4. **Run the application**:
```bash
streamlit run frontend_enhanced.py
```

### Basic Usage

1. **Upload Data**: Use the sidebar to upload CSV, RDS, or SAS7BDAT files
2. **Ask Questions**: Type natural language questions about your data
3. **View Results**: Get both tabular data and interactive visualizations
4. **Explore**: Use the conversation history to build upon previous queries

## 📊 Supported Data Formats

### File Types
- **CSV**: Comma-separated values with automatic delimiter detection
- **RDS**: R data files using pyreadr
- **SAS7BDAT**: SAS dataset files
- **SQLite**: Database files (.db)

### Database Connections
- **SQL Server**: Direct connection with ODBC driver
- **MySQL**: Standard MySQL connections
- **PostgreSQL**: PostgreSQL database support
- **SQLite**: Local SQLite databases

## 🔍 Natural Language Query Examples

### Clinical Trial Queries
```
"Show me patients over 65 years old"
"What are the most common adverse events?"
"Compare treatment response rates between groups"
"Show me the trend in laboratory values over time"
"Find patients with missing baseline data"
"Calculate the average age by treatment group"
```

### General Data Analysis
```
"What's the distribution of sales by region?"
"Show me the top 10 customers by revenue"
"Find correlations between variables"
"Identify outliers in the dataset"
"Compare performance across different categories"
```

## 📈 Visualization Types

### Standard Charts
- **Bar Charts**: Categorical comparisons
- **Line Charts**: Time series and trends
- **Scatter Plots**: Correlation analysis
- **Histograms**: Distribution analysis
- **Box Plots**: Statistical summaries
- **Heatmaps**: Multi-dimensional data
- **Pie Charts**: Proportional data

### Clinical-Specific Charts
- **Kaplan-Meier Plots**: Survival analysis
- **Forest Plots**: Meta-analysis results
- **Waterfall Plots**: Efficacy response
- **Adverse Event Matrices**: Safety data visualization
- **Laboratory Shift Tables**: Lab value changes
- **Patient Flow Diagrams**: Study enrollment flow

## 🏗️ Architecture

### Core Components

1. **Natural Language Processor** (`nl_query_processor.py`)
   - Query intent extraction
   - Clinical terminology recognition
   - Code generation (SQL/Python)

2. **Schema Inference Engine** (`schema_inference.py`)
   - Data type detection
   - Relationship inference
   - Data quality assessment

3. **Visualization Engine** (`visualization_engine.py`)
   - Chart type recommendation
   - Interactive visualization creation
   - Clinical-specific chart generation

4. **Enhanced Frontend** (`frontend_enhanced.py`)
   - Streamlit-based UI
   - Real-time query processing
   - Multi-format data support

### Data Flow

```
User Query → NL Processor → Intent Extraction → Code Generation → Execution → Visualization → Results
```

## 🔧 Configuration

### Environment Variables
```python
# config.py
OPENAI_API_KEY = "your-openai-api-key"
LANGCHAIN_API_KEY = "your-langchain-api-key"
LANGCHAIN_PROJECT = "smartsql-project"
```

### Database Configuration
```python
# For SQL Server
DB_HOST = "your-server"
DB_NAME = "your-database"
DB_USER = "your-username"
DB_PASSWORD = "your-password"
```

## 📚 API Reference

### Natural Language Processor

```python
from nl_query_processor import NaturalLanguageQueryProcessor

processor = NaturalLanguageQueryProcessor()
result = processor.process_query(
    query="Show me patients over 65",
    schema_info=schema_info,
    data_source=DataSource.SQL
)
```

### Schema Inference Engine

```python
from schema_inference import SchemaInferenceEngine

engine = SchemaInferenceEngine()
schema_info = engine.analyze_schema(dataframe, "table_name")
```

### Visualization Engine

```python
from visualization_engine import VisualizationEngine, VisualizationConfig

engine = VisualizationEngine()
config = engine.auto_recommend_visualization(data)
fig = engine.create_visualization(data, config)
```

## 🧪 Testing

### Unit Tests
```bash
python -m pytest tests/
```

### Integration Tests
```bash
python -m pytest tests/integration/
```

### Example Data
The repository includes sample clinical trial data in the `data/` directory for testing purposes.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

### Development Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements_dev.txt

# Run tests
pytest
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

### Common Issues

1. **API Key Errors**: Ensure your OpenAI API key is correctly configured
2. **Database Connection Issues**: Check your database credentials and network connectivity
3. **Memory Issues**: For large datasets, consider using data sampling or chunking
4. **File Format Issues**: Ensure your files are in supported formats and not corrupted

### Getting Help

- **Documentation**: Check this README and inline code documentation
- **Issues**: Report bugs and feature requests on GitHub
- **Discussions**: Join community discussions for questions and ideas

## 🔮 Roadmap

### Upcoming Features
- [ ] Multi-language support (Spanish, French, German)
- [ ] Advanced statistical analysis integration
- [ ] Real-time collaboration features
- [ ] Mobile app support
- [ ] Advanced security and authentication
- [ ] Cloud deployment options
- [ ] API endpoints for external integration

### Version History
- **v2.0.0**: Enhanced natural language processing and clinical trial support
- **v1.5.0**: Added schema inference and advanced visualizations
- **v1.0.0**: Initial release with basic SQL query processing

## 🙏 Acknowledgments

- OpenAI for GPT-4 language model
- LangChain for LLM framework
- Streamlit for web interface
- Plotly for interactive visualizations
- Pandas and NumPy for data processing

---

**SmartSQL** - Making data analysis accessible through natural language processing and intelligent automation.


