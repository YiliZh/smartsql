import os
import pandas as pd
import streamlit as st
import sqlalchemy
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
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
from config import OPENAI_API_KEY
import tempfile
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
import matplotlib.pyplot as plt
import plotly.express as px
from pydantic import BaseModel, Field
import io

class ViewDBAttrInput(BaseModel):
    table_name: str = Field(..., description="Name of the table to retrieve metadata for")

def read_metadata(metadata_path):
    """
    读取 metadata.xlsx 中的 eCRF Form 和 Field List 表：
      - 使用 eCRF Form 中的 Form Code 构造映射，映射值为 "F_<Form ID>"（Form ID 格式化为3位数）
      - Field List 中 Form Code 为 "Common" 的字段为所有表共享的字段
      - 其它字段按各自的 Form Code 归类
    最终返回的结构格式为：
    {
        "F_003": {
            "description": "表描述",
            "columns": [
                { "name": "Common字段1", "description": "描述", "type": "数据类型" },
                { "name": "表特有字段1", "description": "描述", "type": "数据类型" },
                ...
            ]
        },
        ...
    }
    """
    # 读取两个 sheet
    xls = pd.ExcelFile(metadata_path)
    df_form = pd.read_excel(xls, sheet_name="eCRF Form")
    df_field = pd.read_excel(xls, sheet_name="Field List")
    
    # 构造映射：以 eCRF Form 的 Form Code 为键，映射值为 {"table_name": "F_<Form ID>", "description": Form Name}
    mapping = {}
    for _, row in df_form.iterrows():
        form_code = str(row["Form Code"]).strip()
        form_id = str(row["Form ID"]).strip().zfill(3)  # 格式化为3位数
        form_name = str(row["Form Name"]).strip()
        table_name = f"F_{form_id}"
        mapping[form_code] = {"table_name": table_name, "description": form_name}
    
    # 分离 Field List 中的 common 字段和各个表的特有字段
    common_columns = []  # 存储 Form Code 为 "Common" 的字段
    specific_columns = {}  # key: Form Code, value: 列表
    for _, row in df_field.iterrows():
        form_code = str(row["Form Code"]).strip()
        column_name = str(row["Field Name"]).strip()
        column_desc = str(row["Field Label"]).strip()
        column_type = str(row["Field Type"]).strip()
        col_info = {"name": column_name, "description": column_desc, "type": column_type}
        
        if form_code == "Common":
            common_columns.append(col_info)
        else:
            if form_code not in specific_columns:
                specific_columns[form_code] = []
            specific_columns[form_code].append(col_info)
    
    # 构造最终的 metadata 结构：每个表的 columns 先包含 common_columns，再追加该表特有的字段
    metadata = {}
    for form_code, info in mapping.items():
        table_name = info["table_name"]
        metadata[table_name] = {
            "description": info["description"],
            "columns": []
        }
        # 先添加所有共享字段
        metadata[table_name]["columns"].extend(common_columns)
        # 添加该表对应的特有字段（如果有）
        if form_code in specific_columns:
            metadata[table_name]["columns"].extend(specific_columns[form_code])
    
    return metadata

executed_query_log = []  # Use a global list instead of st.session_state
class LoggedQuerySQLDatabaseTool(QuerySQLDatabaseTool):
    def _run(self, query: str, *args, **kwargs):
        """
        Override the execution method to log SQL queries before executing them.
        """
        global executed_query_log  # Use the global list

        # Log the executed SQL query
        executed_query_log.append(query)
        print(f"Global Query Log Updated")

        # Proceed with execution
        return super()._run(query, *args, **kwargs)


if "db" not in st.session_state:
    st.session_state["db"] = None
if "db_connected" not in st.session_state:
    st.session_state["db_connected"] = False
if "metadata" not in st.session_state:
    st.session_state["metadata"] = None
if "messages" not in st.session_state:
    st.session_state["messages"] = []


# OpenAI API Key
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# 初始化 LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# **Streamlit 界面**
st.markdown("<h2 style ='color: black;'>Dynamic Multi-Dataset Dashboard with LLM Interaction</h2>", unsafe_allow_html=True)

# **用户输入数据库信息或上传.db文件**
# **侧边栏：选择数据源类型**
st.sidebar.header("Select Data Source")
data_source = st.sidebar.radio("Choose how to provide data:", ["Upload SQLite File", "Connect to SQL Server"])

# **上传 SQLite 数据库**
if data_source == "Upload SQLite File":
    st.sidebar.subheader("Upload SQLite Database")
    db_file = st.sidebar.file_uploader("Upload your SQLite database file:", type=["db"])

    if db_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".db") as temp_file:
            temp_file.write(db_file.read())
            db_path = temp_file.name  # 确保正确的路径

        st.sidebar.success("SQLite database uploaded successfully! 🎉")

        # 读取数据库表
        @st.cache_data
        def load_sqlite_data(db_path):
            datasets = {}
            try:
                db = SQLDatabase.from_uri(f"sqlite:///{db_path}")
                tables = db.get_usable_table_names()
                
                # Open connection using SQLAlchemy engine
                engine = sqlalchemy.create_engine(f"sqlite:///{db_path}")

                with engine.connect() as conn:  # Use SQLAlchemy to connect instead
                    for table in tables:
                        datasets[table] = pd.read_sql(f"SELECT * FROM {table} LIMIT 100", conn)
                
                return datasets
            
            except Exception as e:
                st.error(f"Error loading SQLite database: {e}")
                return {}
            
        st.session_state["db"] = SQLDatabase.from_uri(f"sqlite:///{db_path}")
        st.session_state["datasets"] = load_sqlite_data(db_path)


# **连接到 SQL Server**
elif data_source == "Connect to SQL Server":
    st.sidebar.subheader("SQL Server Connection")
    db_host = st.sidebar.text_input("Database Host", "cmsnj1app01")
    db_name = st.sidebar.text_input("Database Name", "daria_test")
    db_user = st.sidebar.text_input("Username", "lliu")
    db_password = st.sidebar.text_input("Password", "WelcometoMars!", type="password")  # 隐藏密码
    "study: P1101-COVID-19"

    if st.sidebar.button("Connect", key="db_connect"):
        st.session_state["db_connected"] = False
        st.session_state["graph_ready"] = False

        # **创建数据库连接**
        try:
            engine = sqlalchemy.create_engine(
                f"mssql+pyodbc://{db_user}:{db_password}@{db_host}/{db_name}?driver=ODBC+Driver+17+for+SQL+Server"
            )

            # **检查数据库连接**
            with engine.connect() as conn:
                st.sidebar.success("Database connection successful! 🎉")
                st.session_state["db_connected"] = True
                st.session_state["engine"] = engine

            # **加载数据库数据**
            @st.cache_data
            def load_sqlserver_data(_engine):
                datasets = {}
                try:
                    db = SQLDatabase(_engine)
                    tables = db.get_usable_table_names()
                    for table in tables:
                        with _engine.connect() as conn:
                            query = f"SELECT TOP 100 * FROM {table}"
                            datasets[table] = pd.read_sql(query, conn)

                    return datasets
                except Exception as e:
                    st.error(f"Error loading data from database: {e}")
                    return {}

            st.session_state["db"] = SQLDatabase(st.session_state["engine"])
            st.session_state["datasets"] = load_sqlserver_data(st.session_state["engine"])
            
            result_counts = pd.DataFrame()
            result_laboratory = pd.DataFrame()

            query_counts = """
            SELECT 
                (SELECT COUNT(DISTINCT Subject_Id) FROM F_003) AS total_patients,
                (SELECT COUNT(DISTINCT Subject_Id) FROM F_003) AS total_rand_patients,
                (SELECT COUNT(DISTINCT Subject_Id) FROM F_033 WHERE LBYN = 'Y') AS total_trt_patients,
                (SELECT COUNT(*) FROM F_003 WHERE Form_Status = 'Discontinued') AS total_discon_patients,
                (SELECT COUNT(DISTINCT Subject_Id) FROM F_027 WHERE AESEQ IS NOT NULL) AS total_ae_patients,
                (SELECT COUNT(DISTINCT Subject_Id) FROM F_027 WHERE AESER = 'Y') AS total_sae_patients,
                (SELECT COUNT(DISTINCT Subject_Id) FROM F_027 WHERE AEREL = 'Related' OR AEREL = 'Probably Related') AS total_related_patients,
                (SELECT COUNT(DISTINCT Subject_Id) FROM F_027 WHERE AETERM = 'certain pt') AS total_pt_patients
            """

            query_laboratory = """
            SELECT 
                LBDAT, 
                LBORRES_WBC 
            FROM F_040
            WHERE 
                LBDAT IS NOT NULL 
                AND LBORRES_WBC IS NOT NULL;
            """

            try:
                with engine.connect() as conn:
                    result_counts = pd.read_sql(query_counts, conn)
                    result_laboratory = pd.read_sql(query_laboratory, conn)
                    result_laboratory["LBDAT"] = pd.to_datetime(result_laboratory["LBDAT"], errors="coerce")
                    result_laboratory["LBORRES_WBC"] = pd.to_numeric(result_laboratory["LBORRES_WBC"], errors="coerce")
                    result_laboratory = result_laboratory.dropna(subset=["LBDAT", "LBORRES_WBC"])

                    CONVERSION_THRESHOLD = 20
                    result_laboratory["LBORRES_WBC_10³μL"] = result_laboratory["LBORRES_WBC"].apply(
                        lambda x: x / 1000 if x > CONVERSION_THRESHOLD else x
                    )#units not constant
                    st.session_state["result_laboratory"] = result_laboratory


                try:
                    st.session_state["total_patients"] = result_counts.iloc[0, 0]
                    st.session_state["total_rand_patients"] = result_counts.iloc[0, 1]
                    st.session_state["total_trt_patients"] = result_counts.iloc[0, 2]
                    st.session_state["total_discon_patients"] = result_counts.iloc[0, 3]
                    st.session_state["total_ae_patients"] = result_counts.iloc[0, 4]
                    st.session_state["total_sae_patients"] = result_counts.iloc[0, 5]
                    st.session_state["total_related_patients"] = result_counts.iloc[0, 6]
                    st.session_state["total_pt_patients"] = result_counts.iloc[0, 7]
                except IndexError:
                    st.error("Query returned no results. Please check the database tables.")
                    st.session_state["total_patients"] = 0
                    st.session_state["total_rand_patients"] = 0
                    st.session_state["total_trt_patients"] = 0
                    st.session_state["total_discon_patients"] = 0
                    st.session_state["total_ae_patients"] = 0
                    st.session_state["total_sae_patients"] = 0
                    st.session_state["total_related_patients"] = 0
                    st.session_state["total_pt_patients"] = 0

            except Exception as e:
                st.error(f"Database query failed: {str(e)}")
                st.session_state["total_patients"] = 0
                st.session_state["total_rand_patients"] = 0
                st.session_state["total_trt_patients"] = 0
                st.session_state["total_discon_patients"] = 0
                st.session_state["total_ae_patients"] = 0
                st.session_state["total_sae_patients"] = 0
                st.session_state["total_related_patients"] = 0
                st.session_state["total_pt_patients"] = 0
                st.session_state["result_laboratory"] = pd.DataFrame()

        except Exception as e:
            st.sidebar.error(f"Failed to connect: {e}")
            st.session_state["db_connected"] = False
            st.session_state["result_laboratory"] = pd.DataFrame() 
            datasets = {} 


    
# **显示加载数据表**
if "datasets" in st.session_state and st.session_state["datasets"]:

    required_keys = ["total_patients", "total_rand_patients", "total_trt_patients", "total_discon_patients",
    "total_ae_patients", "total_sae_patients", "total_related_patients", "total_pt_patients"]
    if not all(key in st.session_state for key in required_keys):
        st.error("Study metrics data is missing. Please reconnect to the database.")
        st.stop()

    st.subheader("Choose a dataset for interaction:")
    selected_dataset = st.selectbox(
        "Select a dataset:", options=list(st.session_state["datasets"].keys())
    )

    if selected_dataset:
        data = st.session_state["datasets"][selected_dataset]  # Retrieve selected table data
        st.subheader(f"Dataset Preview: {selected_dataset}")
        st.dataframe(data.head())  # Display only selected dataset

    st.markdown("### Study Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Total Patients Enrolled", value=st.session_state.get("total_patients", "N/A"))
    with col2:
        st.metric(label="Total Randomized Patients", value=st.session_state.get("total_rand_patients", "N/A"))
    with col3:
        st.metric(label="Total Treated Patients", value=st.session_state.get("total_trt_patients", "N/A"))
    with col4:
        st.metric(label="Total Patients Discontinued", value=st.session_state.get("total_discon_patients", "N/A"))

    st.markdown("### Adverse Events Summary & WBC Trends")
    col_table, col_chart = st.columns([4, 6])
    ae_data = pd.DataFrame({
        "Category": [
            "Total Patients with AE",
            "Total Patients with SAE",
            "Total Patients with Related AE",
            "Total Patients with Certain PT"
        ],
        "Number": [
            st.session_state.get("total_ae_patients", "N/A"),
            st.session_state.get("total_sae_patients", "N/A"),
            st.session_state.get("total_related_patients", "N/A"),
            st.session_state.get("total_pt_patients", "N/A")
        ]
    })

    with col_table:
        st.markdown("**Adverse Events Summary**")
        # st.dataframe(
        #     ae_data,
        #     height=300,  # 固定表格高度
        #     use_container_width=True
        # )
        # st.dataframe(
        #     ae_data.set_index("Category"),
        #     height=400,  # 固定高度
        #     use_container_width=True
        # )
        st.table(ae_data.set_index("Category"))

    with col_chart:
        st.markdown("**WBC Trends Over Study Days**")
        result_laboratory = st.session_state.get("result_laboratory", pd.DataFrame())
        if not result_laboratory.empty:
            fig = px.scatter(
                result_laboratory,
                x="LBDAT",
                y="LBORRES_WBC_10³μL",
                trendline="lowess",
                labels={"LBORRES_WBC_10³μL": "WBC (10³/μL)", "LBDAT": "Date"},
                title="",
                height=400  # 控制图表高度
            )
            fig.update_layout(
                margin=dict(l=20, r=20, t=30, b=20),  # 紧凑布局
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No WBC data available.")


    

    # st.table(ae_data)
    # st.markdown("### WBC Trends Over Study Days")

    # if not result_laboratory.empty:
    # #     plt.figure(figsize=(10, 4))
    # #     plt.plot(result_laboratory["LBDAT"], result_laboratory["LBORRES_WBC_10³μL"], marker="o", linestyle="-")
    # #     plt.xlabel("Study Day")
    # #     plt.ylabel("WBC (10^3/μL)")
    # #     plt.title("WBC Levels Over Time")
    # #     plt.xticks(rotation=45)
    # #     st.pyplot(plt)
    # # else:
    # #     st.warning("No WBC data available.")
    #     fig = px.scatter(
    #         result_laboratory,
    #         x="LBDAT",
    #         y="LBORRES_WBC_10³μL",
    #         trendline="lowess",
    #         labels={"LBORRES_WBC_10³μL": "WBC (10³/μL)", "LBDAT": "Date"},
    #         title="Interactive WBC Trends"
    #     )
    #     fig.update_layout(hovermode="x unified")
    #     st.plotly_chart(fig)    
if st.session_state["db_connected"]:
    st.sidebar.markdown("---")
    st.sidebar.header("Metadata Options")
    # +++ 连接成功后显示metadata上传组件 +++
    upload_option = st.sidebar.radio("Upload the metadata for the db?", ("No", "Yes"))
    uploaded_metadata = None

    if upload_option == "Yes":
        uploaded_metadata = st.sidebar.file_uploader(
            "Upload metadata data",
            type=["xlsx"],
            help="Provide table schema information for enhanced queries")
        if uploaded_metadata is not None and st.sidebar.button("Confirm Upload"):
            try:
                with io.BytesIO(uploaded_metadata.getvalue()) as f:
                    metadata = read_metadata(f)
                    st.session_state["metadata"] = metadata
                    st.sidebar.success("Metadata loaded successfully!")
            except Exception as e:
                st.sidebar.error(f"Metadata error: {str(e)}")
    else:
        st.session_state["metadata"] = None
        st.sidebar.info("Using default database schema without metadata")


query_gen_system = """
ROLE:
You are an agent designed to interact with a SQL database. You have access to tools for interacting with the database.
GOAL:
Given an input question, create a syntactically correct SQL Server query to run, then look at the results of the query and return the answer.
INSTRUCTIONS:
- Only use the below tools for the following operations.
- Only use the information returned by the below tools to construct your final answer.
- To start you should ALWAYS look at the tables in the database to see what you can query. Do NOT skip this step.
- Then you should query the schema of the most relevant tables.
- Write your query based upon the schema of the tables. You MUST double-check your query before executing it.
- Unless the user specifies a specific number of examples they wish to obtain, always limit your query to at most 5 results.
- You can order the results by a relevant column to return the most interesting examples in the database.
- Never query for all the columns from a specific table, only ask for the relevant columns given the question.
- If you get an error while executing a query, rewrite the query and try again.
- If the query returns a result, use check_result tool to check the query result.
- If the query result is empty, think about the table schema, rewrite the query, and try again.
- DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database."""

query_check_system = """You are a SQL expert with a strong attention to detail.
Double check the SQLite query for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

If there are any of the above mistakes, rewrite the query. If there are no mistakes, just reproduce the original query.

Execute the correct query with the appropriate tool."""

query_result_check_system = """You are grading the result of a SQL query from a DB.
- Check that the result is not empty.
- If it is empty, instruct the system to re-try!"""

query_check_prompt = ChatPromptTemplate([("system", query_check_system), ("user", "{query}")])
query_check = query_check_prompt | llm

query_result_check_prompt = ChatPromptTemplate([("system", query_result_check_system), ("user", "{query_result}")])
query_result_check = query_result_check_prompt | llm

@tool
def check_result(query_result: str) -> str:
    """
    Use this tool to check the query result from the database to confirm it is not empty and is relevant.
    """
    return query_result_check.invoke(query_result).content


# **创建 LLM 交互 graph**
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

def handle_tool_error(state) -> dict:
    error = state.get("error")
    tool_calls = state["messages"][-1].tool_calls

    return {
        "messages": [
            ToolMessage(content=f"Error: {repr(error)}\n Please fix your mistake", tool_call_id=tc["id"])
            for tc in tool_calls
        ]
    }

def create_tool_node_with_fallback(tools: list) -> dict:
    return ToolNode(tools).with_fallbacks([RunnableLambda(handle_tool_error)], exception_key="error")

# **构建 LLM Graph**
if "db" not in st.session_state or st.session_state["db"] is None:
    st.warning("No database connected or uploaded yet.")
    st.stop()
else:
    db = st.session_state["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = toolkit.get_tools()

    # Replace the original tool with our logged version to record sql code
    for i, tool in enumerate(tools):
        if isinstance(tool, QuerySQLDatabaseTool):
            tools[i] = LoggedQuerySQLDatabaseTool(db=db)  # Use modified tool

    tools.append(check_result)

    # +++ 动态切换schema工具 +++
    if st.session_state.get("metadata"):
        tools = [tool for tool in tools if getattr(tool, 'name', '') != "sql_db_schema"]
        @tool("view_db_attr")
        def view_db_attr(table_name):
            """
            Return the schema from the uploaded metadata for the specified table_name.
            
            Input: table_name (str) - Name of the table to retrieve metadata for.
            
            Example:
            view_db_attr("F_003")
            """
            if "metadata" not in st.session_state or st.session_state["metadata"] is None:
                return "No metadata available."
            
            table_schema = st.session_state["metadata"].get(table_name, "Table not found.")
            return str(table_schema)

        tools.append(view_db_attr)
        st.sidebar.info("Privacy mode: only view metadata, not view data itself")

    # 存储工具配置
    st.session_state["tools"] = tools
    st.session_state["db"] = db



# **Chat Panel 在 Sidebar**
if st.session_state.get("db_connected", False) or data_source == "Upload SQLite File":

    st.sidebar.header("Chat Panel")
    st.sidebar.write("Ask questions about your uploaded dataset.")
    user_input = st.sidebar.text_area("Enter your question about the dataset:")

    if st.sidebar.button("Submit", key="chat_submit"):
        
            if not user_input.strip():
                st.sidebar.error("Please enter a valid question!")
            elif "datasets" not in st.session_state or not st.session_state["datasets"]:
                st.sidebar.error("Please upload at least one dataset!")
            else:
                if "tools" in st.session_state:
                    tools = st.session_state["tools"]

                    st.session_state.setdefault("messages", [])
                    st.session_state.messages.append(("user", user_input))

                    query_gen_prompt = ChatPromptTemplate([("system", query_gen_system), ("placeholder", "{messages}")])
                    assistant_runnable = query_gen_prompt | llm.bind_tools(tools)
                    
                    builder = StateGraph(State)
                    builder.add_node("assistant", Assistant(assistant_runnable))
                    builder.add_node("tools", create_tool_node_with_fallback(tools))
                    builder.set_entry_point("assistant")
                    builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: END})
                    builder.add_edge("tools", "assistant")

                    memory = MemorySaver()
                    graph = builder.compile(checkpointer=memory)
                    st.session_state["graph"] = graph

                    thread = {"configurable": {"thread_id": "4"}}
                    try:
                        events = list(graph.stream({"messages": st.session_state.messages}, thread, stream_mode="values"))
                        if events:
                            event = events[-1]
                            message = event.get("messages")
                            if message and isinstance(message[-1], AIMessage):
                                assistant_response = message[-1].content
                                st.session_state.messages.append(("assistant", assistant_response))
                                st.sidebar.subheader("Latest Result")
                                st.sidebar.markdown(assistant_response, unsafe_allow_html=True)
                    except Exception as e:
                        st.sidebar.error(f"Error while querying the LLM: {str(e)}")

                else:
                    # CASE 2: 工具未初始化时的错误处理
                    st.sidebar.error(
                        "Toolset not initialized! Please:\n"
                        "1. Reconnect to database\n"
                        "2. Ensure metadata is properly uploaded (if needed)\n"
                        "3. Try your question again"
                    )
                    st.session_state.messages.append(("assistant", "System configuration error. Please reconnect to database."))
                        

                st.sidebar.subheader("Conversation History")
                for role, content in st.session_state.messages:
                    st.sidebar.write(f"**{role.capitalize()}**: {content}")

                st.sidebar.subheader("Executed SQL Queries")

                if executed_query_log:  # Check if queries exist
                    for idx, sql_query in enumerate(executed_query_log, start=1):
                        st.sidebar.write(f"**Query {idx}:** `{sql_query}`")
                else:
                    st.sidebar.write("No SQL queries have been executed yet.")


