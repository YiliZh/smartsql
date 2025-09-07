import os
import sys
import pandas as pd
import streamlit as st
import sqlalchemy
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import tools_condition
from langgraph.prebuilt.tool_node import ToolNode
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain.agents import tool
from langgraph.graph.message import AnyMessage, add_messages
from langchain_core.runnables import Runnable, RunnableConfig
from typing_extensions import TypedDict
from typing import Annotated
import config
import tempfile
import pyreadr
from pydantic import BaseModel, Field
import numpy as np
from datetime import datetime
import json
from io import StringIO

# Try to import optional dependencies
try:
    from langchain_community.utilities import SQLDatabase
    from langchain_community.agent_toolkits import SQLDatabaseToolkit
    from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
    HAS_LANGCHAIN_COMMUNITY = True
except ImportError:
    HAS_LANGCHAIN_COMMUNITY = False
    print("Warning: langchain_community not available. SQL features will be limited.")

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    print("Warning: plotly not available. Advanced visualizations will be limited.")

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Some visualizations will be limited.")

# Global variables for logging
executed_query_log = []
executed_code_log = []

# Define LoggedQuerySQLDatabaseTool only if langchain_community is available
if HAS_LANGCHAIN_COMMUNITY:
    class LoggedQuerySQLDatabaseTool(QuerySQLDatabaseTool):
        def _run(self, query: str, *args, **kwargs):
            """Override the execution method to log SQL queries before executing them."""
            global executed_query_log
            executed_query_log.append(query)
            print(f"Global Query Log Updated")
            return super()._run(query, *args, **kwargs)
else:
    # Create a dummy class if langchain_community is not available
    class LoggedQuerySQLDatabaseTool:
        def __init__(self, *args, **kwargs):
            pass
        def _run(self, query: str, *args, **kwargs):
            return "SQL functionality not available - langchain_community not installed"

# Use API key from config.py
from config import OPENAI_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Enhanced Natural Language Query Processing System
nl_query_system = """
ROLE:
You are an expert SQL query generator specializing in natural language to SQL conversion. You excel at understanding user intent and translating it into precise, efficient SQL queries.

GOAL:
Convert natural language questions into accurate SQL queries that reflect both user intent and dataset structure.

INSTRUCTIONS:
1. **Understand Intent**: Parse the user's question to identify:
   - What data they want to see
   - Any filtering conditions
   - Aggregation requirements (counts, averages, etc.)
   - Sorting preferences
   - Time-based analysis needs

2. **Schema Awareness**: Always consider the available tables and their relationships:
   - Use appropriate JOINs when data spans multiple tables
   - Respect foreign key relationships
   - Handle data type conversions appropriately

3. **Query Optimization**: Generate efficient queries by:
   - Using appropriate WHERE clauses to filter data
   - Limiting results when appropriate (default to 100 rows max)
   - Using proper indexing hints when available
   - Avoiding SELECT * unless specifically requested

4. **Error Prevention**: Ensure queries are:
   - Syntactically correct for the target database
   - Handle NULL values appropriately
   - Use proper date/time formatting
   - Include proper escaping for string literals

5. **Clinical Trial Context**: For clinical trial data, consider:
   - Patient demographics and randomization
   - Adverse events and safety data
   - Laboratory values and vital signs
   - Study timelines and visit schedules
   - Treatment groups and dosing

Always validate your query before execution and explain the logic behind your SQL generation.
"""

# Enhanced code generation system
enhanced_code_gen_system = """
ROLE:
You are an expert Python data analyst specializing in clinical trial data analysis. You excel at generating efficient, accurate pandas/NumPy code for complex data analysis tasks.

GOAL:
Generate precise, efficient Python code that addresses user queries while following best practices for clinical trial data analysis.

INSTRUCTIONS:
1. **Understand the Query**: Parse the user's intent and identify:
   - Data sources and tables involved
   - Analysis type (descriptive, inferential, exploratory)
   - Specific metrics or insights requested
   - Clinical trial context and requirements

2. **Generate Optimal Code**: Create code that:
   - Uses appropriate pandas operations for efficiency
   - Handles missing data appropriately for clinical trials
   - Implements proper statistical methods
   - Follows clinical data analysis best practices
   - Includes data validation and quality checks

3. **Clinical Trial Considerations**: For clinical data:
   - Respect patient privacy and data integrity
   - Use appropriate statistical methods
   - Handle censored data appropriately
   - Consider regulatory requirements
   - Implement proper safety signal detection

4. **Code Quality**: Ensure code is:
   - Well-commented and documented
   - Efficient and scalable
   - Error-resistant with proper exception handling
   - Reproducible and version-controlled
   - Following PEP 8 standards

5. **Result Presentation**: Generate code that:
   - Provides clear, interpretable results
   - Includes appropriate visualizations
   - Highlights key findings and insights
   - Presents statistical significance where applicable
   - Formats output for clinical reporting

Always validate your code before execution and explain the analytical approach.
"""

# Enhanced Data Ingestion System
@st.cache_data
def load_enhanced_data(uploaded_files):
    """
    Enhanced data loading function that supports multiple formats and provides
    comprehensive schema inference and data quality assessment.
    """
    if not uploaded_files:
        return {}, {}

    datasets = {}
    schema_info = {}
    
    for uploaded_file in uploaded_files:
        try:
            base_name, ext = os.path.splitext(uploaded_file.name)
            ext = ext.lower().strip()
            
            # Read file based on extension
            if ext == ".csv":
                df = pd.read_csv(uploaded_file)
            elif ext == ".rds":
                with tempfile.NamedTemporaryFile(delete=False, suffix=".rds") as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_file_path = temp_file.name
                
                read_results = pyreadr.read_r(temp_file_path)
                os.unlink(temp_file_path)
                df = read_results[None]
            elif ext == ".sas7bdat":
                with tempfile.NamedTemporaryFile(delete=False, suffix=".sas7bdat") as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_file_path = temp_file.name
                df = pd.read_sas(temp_file_path, encoding="utf-8")
            else:
                st.error(f"Unsupported file type: {ext}")
                continue
            
            # Store in global environment for LLM tools
            globals()[base_name] = df
            datasets[base_name] = df
            
            # Generate basic schema information
            schema_info[base_name] = {
                'shape': df.shape,
                'columns': {col: {'dtype': str(df[col].dtype)} for col in df.columns},
                'data_quality': {
                    'missing_data_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
                }
            }
            
        except Exception as e:
            st.error(f"Error loading file {uploaded_file.name}: {e}")
    
    return datasets, schema_info

# Enhanced visualization functions
def create_enhanced_visualization(data, query_type="general"):
    """Create enhanced visualizations based on data characteristics."""
    if data.empty or not HAS_PLOTLY:
        return None
    
    # Determine optimal visualization based on data structure
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    categorical_cols = data.select_dtypes(include=['object', 'category']).columns
    datetime_cols = data.select_dtypes(include=['datetime64']).columns
    
    if len(numeric_cols) >= 2 and len(categorical_cols) >= 1:
        # Multi-dimensional data - create subplot
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Distribution', 'Correlation', 'Categorical Analysis', 'Time Series'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Distribution plot
        if len(numeric_cols) > 0:
            fig.add_trace(
                go.Histogram(x=data[numeric_cols[0]], name="Distribution"),
                row=1, col=1
            )
        
        # Correlation heatmap
        if len(numeric_cols) >= 2:
            corr_matrix = data[numeric_cols].corr()
            fig.add_trace(
                go.Heatmap(z=corr_matrix.values, 
                          x=corr_matrix.columns, 
                          y=corr_matrix.columns,
                          colorscale='RdBu'),
                row=1, col=2
            )
        
        # Categorical analysis
        if len(categorical_cols) > 0:
            cat_counts = data[categorical_cols[0]].value_counts().head(10)
            fig.add_trace(
                go.Bar(x=cat_counts.index, y=cat_counts.values, name="Categories"),
                row=2, col=1
            )
        
        # Time series if available
        if len(datetime_cols) > 0 and len(numeric_cols) > 0:
            fig.add_trace(
                go.Scatter(x=data[datetime_cols[0]], 
                          y=data[numeric_cols[0]], 
                          mode='lines+markers',
                          name="Time Series"),
                row=2, col=2
            )
        
        fig.update_layout(height=800, showlegend=False, title_text="Comprehensive Data Analysis")
        return fig
    
    elif len(numeric_cols) == 1 and len(categorical_cols) == 1:
        # Simple bar chart for categorical vs numeric
        grouped = data.groupby(categorical_cols[0])[numeric_cols[0]].mean()
        fig = px.bar(x=grouped.index, y=grouped.values, 
                    title=f"Average {numeric_cols[0]} by {categorical_cols[0]}")
        return fig
    
    elif len(numeric_cols) >= 2:
        # Scatter plot for numeric correlation
        fig = px.scatter(data, x=numeric_cols[0], y=numeric_cols[1], 
                        title=f"{numeric_cols[0]} vs {numeric_cols[1]}")
        return fig
    
    else:
        # Default table view
        return None

# Enhanced tools for the LLM
@tool
def list_available_dataframes() -> str:
    """
    Lists the names of all pandas DataFrames in the global environment.
    """
    dfs = [name for name, obj in globals().items() if isinstance(obj, pd.DataFrame)]
    if not dfs:
        return "No DataFrames found in the global environment."
    return f"Available DataFrames: {', '.join(dfs)}"

@tool
def get_dataframe_info(df_str: str) -> str:
    """
    Input to this tool is a pandas DataFrame name as a string.
    Output includes:
    1. Column names with their data types.
    2. The first 5 rows of data for each column.
    """
    # Retrieve the DataFrame from globals
    df = globals().get(df_str)
    if df is None:
        return f"Error: DataFrame '{df_str}' not found in global scope."

    # Check if the object is a valid pandas DataFrame
    if not isinstance(df, pd.DataFrame):
        return f"Error: '{df_str}' is not a pandas DataFrame."

    # Get column data types
    column_info = df.dtypes.to_string()

    # Get the first 5 rows of data
    try:
        preview = df.head(5).to_string()
    except Exception as e:
        preview = f"Error retrieving preview: {e}"

    # Combine the information
    result = f"Column Data Types:\n{column_info}\n\nFirst 5 Rows of Data:\n{preview}"
    return result

@tool
def enhanced_schema_analysis(table_name: str) -> str:
    """Provide comprehensive schema analysis for a specific table."""
    if table_name not in globals():
        return f"Table '{table_name}' not found in global scope."
    
    df = globals()[table_name]
    
    # Format schema information for LLM consumption
    result = f"Schema Analysis for {table_name}:\n"
    result += f"Shape: {df.shape}\n"
    result += f"Columns: {list(df.columns)}\n"
    
    for col in df.columns:
        result += f"\n{col}:\n"
        result += f"  Type: {df[col].dtype}\n"
        result += f"  Nulls: {df[col].isnull().sum()} ({(df[col].isnull().sum() / len(df)) * 100:.1f}%)\n"
        result += f"  Unique: {df[col].nunique()} ({(df[col].nunique() / len(df)) * 100:.1f}%)\n"
        if pd.api.types.is_numeric_dtype(df[col]):
            result += f"  Range: {df[col].min():.2f} to {df[col].max():.2f}\n"
            result += f"  Mean: {df[col].mean():.2f}\n"
    
    return result

@tool
def enhanced_data_quality_report() -> str:
    """Generate comprehensive data quality report for all loaded datasets."""
    datasets = {name: obj for name, obj in globals().items() if isinstance(obj, pd.DataFrame)}
    
    if not datasets:
        return "No datasets found in global scope."
    
    report = "Data Quality Report:\n"
    report += "=" * 50 + "\n"
    
    for name, df in datasets.items():
        report += f"\nDataset: {name}\n"
        report += f"Shape: {df.shape}\n"
        report += f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n"
        report += f"Missing Data: {df.isnull().sum().sum()} cells\n"
        report += f"Duplicate Rows: {df.duplicated().sum()}\n"
        
        # Column quality summary
        for col in df.columns:
            null_pct = (df[col].isnull().sum() / len(df)) * 100
            if null_pct > 10:  # Flag columns with >10% missing data
                report += f"  ⚠️  {col}: {null_pct:.1f}% missing\n"
    
    return report

# Enhanced Python execution tool
class EnhancedPythonREPL:
    """Enhanced Python REPL with better error handling and result analysis."""
    
    def __init__(self):
        pass
    
    def run(self, command: str) -> str:
        """Run command with enhanced error handling and result analysis."""
        old_stdout = sys.stdout
        sys.stdout = mystdout = StringIO()
        
        try:
            # Check if the command is an expression
            result = eval(command, globals())
            sys.stdout = old_stdout
            
            # Analyze result type and provide enhanced output
            if isinstance(result, pd.DataFrame):
                return f"DataFrame with shape {result.shape}:\n{result.head().to_string()}"
            elif isinstance(result, pd.Series):
                return f"Series with {len(result)} elements:\n{result.head().to_string()}"
            else:
                return str(result)
                
        except SyntaxError:
            # If not an expression, execute it
            try:
                exec(command, globals())
                sys.stdout = old_stdout
                output = mystdout.getvalue()
                
                # Check if any DataFrames were created or modified
                new_dfs = [name for name, obj in globals().items() 
                          if isinstance(obj, pd.DataFrame) and name not in ['pd', 'np']]
                
                if new_dfs:
                    output += f"\nAvailable DataFrames: {', '.join(new_dfs)}"
                
                return output
                
            except Exception as e:
                sys.stdout = old_stdout
                return f"Error: {str(e)}"
        except Exception as e:
            sys.stdout = old_stdout
            return f"Error: {str(e)}"

@tool
def enhanced_python_exec_tool(code: str) -> str:
    """Enhanced Python execution tool with better result analysis."""
    result = EnhancedPythonREPL().run(code)
    executed_code_log.append([code])
    return result

# Helper functions
def create_tool_node_with_fallback(tools: list) -> dict:
    return ToolNode(tools).with_fallbacks([RunnableLambda(handle_tool_error)], exception_key="error")

def handle_tool_error(state) -> dict:
    error = state.get("error")
    tool_calls = state["messages"][-1].tool_calls
    
    return {
        "messages": [
            ToolMessage(content=f"Error: {repr(error)}\n Please fix your mistake", tool_call_id=tc["id"])
            for tc in tool_calls
        ]
    }

def process_python_query(question, datasets):
    """Process natural language queries using Python/pandas analysis."""
    st.session_state.setdefault("messages", [])
    st.session_state.messages.append(("user", question))
    
    # Enhanced tools for Python analysis
    tools = [
        list_available_dataframes,
        get_dataframe_info,
        enhanced_python_exec_tool,
        enhanced_schema_analysis,
        enhanced_data_quality_report
    ]
    
    # Create enhanced assistant
    query_gen_prompt = ChatPromptTemplate.from_messages([
        ("system", enhanced_code_gen_system),
        ("placeholder", "{messages}")
    ])
    assistant_runnable = query_gen_prompt | llm.bind_tools(tools)
    
    # Build graph
    class State(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]
    
    class Assistant:
        def __init__(self, runnable: Runnable):
            self.runnable = runnable
        
        def __call__(self, state: State, config: RunnableConfig):
            while True:
                state = {**state}
                result = self.runnable.invoke(state)
                
                if not result.tool_calls and (not result.content or isinstance(result.content, list) and not result.content[0].get("text")):
                    messages = state["messages"] + [("user", "Respond with a real output.")]
                    state = {**state, "messages": messages}
                else:
                    break
            return {"messages": result}
    
    builder = StateGraph(State)
    builder.add_node("assistant", Assistant(assistant_runnable))
    builder.add_node("tools", create_tool_node_with_fallback(tools))
    
    builder.set_entry_point("assistant")
    builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "assistant")
    
    memory = MemorySaver()
    graph = builder.compile(checkpointer=memory)
    
    thread = {"configurable": {"thread_id": "python_analysis"}}
    
    try:
        events = list(graph.stream({"messages": st.session_state.messages}, thread, stream_mode="values"))
        
        if events:
            event = events[-1]
            message = event.get("messages")
            if message and isinstance(message[-1], AIMessage):
                assistant_response = message[-1].content
                st.session_state.messages.append(("assistant", assistant_response))
                
                # Display results
                with st.container():
                    st.subheader("📊 Analysis Results")
                    st.markdown(assistant_response, unsafe_allow_html=True)
                    
                    # Show executed code
                    if executed_code_log:
                        with st.expander("🔍 Executed Python Code"):
                            for idx, code in enumerate(executed_code_log[-3:], 1):  # Show last 3
                                st.code(code[0], language="python")
    
    except Exception as e:
        st.error(f"Error processing query: {str(e)}")

def process_sql_query(question):
    """Process natural language queries using SQL."""
    if not HAS_LANGCHAIN_COMMUNITY:
        st.error("SQL functionality requires langchain_community package. Please install it.")
        return
    
    st.session_state.setdefault("messages", [])
    st.session_state.messages.append(("user", question))
    
    # SQL tools
    db = st.session_state["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = toolkit.get_tools()
    
    # Replace with logged version
    for i, tool in enumerate(tools):
        if isinstance(tool, QuerySQLDatabaseTool):
            tools[i] = LoggedQuerySQLDatabaseTool(db=db)
    
    # Enhanced SQL query generation
    query_gen_prompt = ChatPromptTemplate.from_messages([
        ("system", nl_query_system),
        ("placeholder", "{messages}")
    ])
    assistant_runnable = query_gen_prompt | llm.bind_tools(tools)
    
    # Build graph (similar to Python version)
    class State(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]
    
    class Assistant:
        def __init__(self, runnable: Runnable):
            self.runnable = runnable
        
        def __call__(self, state: State, config: RunnableConfig):
            while True:
                state = {**state}
                result = self.runnable.invoke(state)
                
                if not result.tool_calls and (not result.content or isinstance(result.content, list) and not result.content[0].get("text")):
                    messages = state["messages"] + [("user", "Respond with a real output.")]
                    state = {**state, "messages": messages}
                else:
                    break
            return {"messages": result}
    
    builder = StateGraph(State)
    builder.add_node("assistant", Assistant(assistant_runnable))
    builder.add_node("tools", create_tool_node_with_fallback(tools))
    
    builder.set_entry_point("assistant")
    builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "assistant")
    
    memory = MemorySaver()
    graph = builder.compile(checkpointer=memory)
    
    thread = {"configurable": {"thread_id": "sql_analysis"}}
    
    try:
        events = list(graph.stream({"messages": st.session_state.messages}, thread, stream_mode="values"))
        
        if events:
            event = events[-1]
            message = event.get("messages")
            if message and isinstance(message[-1], AIMessage):
                assistant_response = message[-1].content
                st.session_state.messages.append(("assistant", assistant_response))
                
                # Display results
                with st.container():
                    st.subheader("📊 Query Results")
                    st.markdown(assistant_response, unsafe_allow_html=True)
                    
                    # Show executed SQL
                    if executed_query_log:
                        with st.expander("🔍 Executed SQL Queries"):
                            for idx, query in enumerate(executed_query_log[-3:], 1):  # Show last 3
                                st.code(query, language="sql")
    
    except Exception as e:
        st.error(f"Error processing query: {str(e)}")

# Streamlit UI
st.set_page_config(
    page_title="SmartSQL - Enhanced Data Analysis Platform",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.markdown(
    """
    <h1 style='color: #2E86AB; text-align: center; margin-bottom: 30px;'>
        🔬 SmartSQL - Enhanced Data Analysis Platform
    </h1>
    <p style='text-align: center; color: #666; font-size: 18px;'>
        Natural Language Query Processing • Automated Schema Inference • Advanced Visualizations
    </p>
    """,
    unsafe_allow_html=True
)

# Sidebar
with st.sidebar:
    st.header("📊 Data Source Configuration")
    
    # Data source selection
    data_source = st.radio(
        "Choose data source:",
        ["Upload Files (CSV/RDS/SAS7BDAT)", "Connect to SQL Server", "Use Python Analysis"]
    )
    
    if data_source == "Upload Files (CSV/RDS/SAS7BDAT)":
        st.subheader("📁 File Upload")
        uploaded_files = st.file_uploader(
            "Upload your datasets:",
            type=["csv", "rds", "sas7bdat"],
            accept_multiple_files=True,
            help="Support for CSV, RDS, and SAS7BDAT formats"
        )
        
        if uploaded_files:
            datasets, schema_info = load_enhanced_data(uploaded_files)
            # Store datasets in session state for access in main scope
            st.session_state["datasets"] = datasets
            st.session_state["schema_info"] = schema_info
            st.success(f"✅ Loaded {len(datasets)} datasets successfully!")
            
            # Display schema summary
            with st.expander("📋 Schema Summary"):
                for name, schema in schema_info.items():
                    st.write(f"**{name}**: {schema['shape'][0]} rows × {schema['shape'][1]} columns")
                    st.write(f"Missing data: {schema['data_quality']['missing_data_percentage']:.1f}%")
    
    elif data_source == "Connect to SQL Server":
        st.subheader("🗄️ SQL Server Connection")
        db_host = st.text_input("Host", "cmsnj1app01")
        db_name = st.text_input("Database", "daria_test")
        db_user = st.text_input("Username", "lliu")
        db_password = st.text_input("Password", "WelcometoMars!", type="password")
        
        if st.button("🔗 Connect"):
            if not HAS_LANGCHAIN_COMMUNITY:
                st.error("SQL functionality requires langchain_community package. Please install it.")
            else:
                try:
                    engine = sqlalchemy.create_engine(
                        f"mssql+pyodbc://{db_user}:{db_password}@{db_host}/{db_name}?driver=ODBC+Driver+17+for+SQL+Server"
                    )
                    
                    with engine.connect() as conn:
                        st.success("✅ Database connection successful!")
                        st.session_state["db_connected"] = True
                        st.session_state["engine"] = engine
                        st.session_state["db"] = SQLDatabase(engine)
                        
                except Exception as e:
                    st.error(f"❌ Connection failed: {e}")
    
    # Chat Panel
    st.header("💬 Natural Language Query")
    st.write("Ask questions about your data in plain English:")
    
    question = st.text_area(
        "Enter your question:",
        placeholder="e.g., 'Show me the average age by treatment group' or 'What are the most common adverse events?'",
        height=100
    )
    
    if st.button("🚀 Submit Query", type="primary"):
        if not question.strip():
            st.error("Please enter a question!")
        else:
            # Process the query based on data source
            if data_source == "Upload Files (CSV/RDS/SAS7BDAT)" and st.session_state.get("datasets"):
                process_python_query(question, st.session_state["datasets"])
            elif data_source == "Use Python Analysis" and st.session_state.get("datasets"):
                process_python_query(question, st.session_state["datasets"])
            elif data_source == "Connect to SQL Server" and st.session_state.get("db_connected"):
                process_sql_query(question)
            else:
                st.error("Please configure your data source first!")

# Main content area
if st.session_state.get("datasets"):
    st.subheader("📈 Dataset Overview")
    
    # Dataset selection
    datasets = st.session_state["datasets"]
    selected_dataset = st.selectbox("Select a dataset:", options=list(datasets.keys()))
    
    if selected_dataset:
        data = datasets[selected_dataset]
        
        # Display dataset info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Rows", len(data))
        with col2:
            st.metric("Columns", len(data.columns))
        with col3:
            st.metric("Memory Usage", f"{data.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        with col4:
            st.metric("Missing Data", f"{data.isnull().sum().sum()} cells")
        
        # Data preview
        st.subheader(f"📋 Data Preview: {selected_dataset}")
        st.dataframe(data.head(10), width='stretch')
        
        # Enhanced visualizations
        st.subheader("📊 Enhanced Visualizations")
        
        # Create comprehensive visualization
        if HAS_PLOTLY:
            fig = create_enhanced_visualization(data)
            if fig:
                st.plotly_chart(fig, width='stretch')
        else:
            st.warning("Plotly not available. Install plotly for advanced visualizations.")
        
        # Individual chart options
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Custom Charts")
            if HAS_PLOTLY:
                chart_type = st.selectbox("Chart Type:", ["Bar", "Line", "Scatter", "Histogram", "Box Plot"])
                
                if chart_type == "Bar":
                    x_col = st.selectbox("X-axis:", data.columns)
                    y_col = st.selectbox("Y-axis (numeric):", data.select_dtypes(include=[np.number]).columns)
                    if x_col and y_col:
                        fig = px.bar(data, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                        st.plotly_chart(fig, width='stretch')
            else:
                st.warning("Plotly not available. Install plotly for advanced visualizations.")
        
        with col2:
            st.subheader("🔍 Data Quality")
            quality_data = []
            for col in data.columns:
                null_pct = (data[col].isnull().sum() / len(data)) * 100
                quality_data.append({
                    "Column": col,
                    "Type": str(data[col].dtype),
                    "Missing %": f"{null_pct:.1f}%",
                    "Unique": data[col].nunique()
                })
            
            quality_df = pd.DataFrame(quality_data)
            st.dataframe(quality_df, width='stretch')

# Conversation history
if "messages" in st.session_state and st.session_state.messages:
    st.subheader("💬 Conversation History")
    
    for role, content in st.session_state.messages[-5:]:  # Show last 5 messages
        with st.expander(f"{role.capitalize()}: {content[:100]}..."):
            st.write(content)

# Help section
with st.expander("❓ Help & Examples"):
    st.markdown("""
    ### 🚀 Getting Started
    
    1. **Upload Data**: Use the sidebar to upload CSV, RDS, or SAS7BDAT files
    2. **Ask Questions**: Use natural language to query your data
    3. **View Results**: Get both tabular data and visualizations
    
    ### 💡 Example Queries
    
    **For Clinical Trial Data:**
    - "Show me the average age by treatment group"
    - "What are the most common adverse events?"
    - "Compare laboratory values between treatment arms"
    - "Find patients with missing baseline data"
    
    **For General Data:**
    - "What's the distribution of sales by region?"
    - "Show me the top 10 customers by revenue"
    - "Find correlations between variables"
    - "Identify outliers in the dataset"
    
    ### 🔧 Features
    
    - **Natural Language Processing**: Convert plain English to SQL/Python
    - **Automated Schema Inference**: Detect data types and relationships
    - **Enhanced Visualizations**: Interactive charts and graphs
    - **Data Quality Assessment**: Identify missing data and inconsistencies
    - **Clinical Trial Support**: Specialized analysis for clinical data
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🔬 SmartSQL - Enhanced Data Analysis Platform</p>
        <p>Powered by OpenAI GPT-4, LangChain, and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
