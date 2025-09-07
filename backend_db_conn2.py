import os, io, sys
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from typing import Dict, Optional
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import tools_condition
from langgraph.prebuilt.tool_node import ToolNode
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain.agents import tool
import pandas as pd
from pydantic import BaseModel, Field
import sys
from io import StringIO
from langgraph.graph.message import AnyMessage, add_messages
from langchain_core.runnables import Runnable, RunnableConfig
from typing_extensions import TypedDict
from typing import Annotated
from config import Config, OPENAI_API_KEY
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
import sqlalchemy
from langchain_ollama import ChatOllama


# OpenAI API Key
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

llm = ChatOpenAI(model="gpt-4o", temperature=0)

#llm = ChatOllama(model="MFDoom/deepseek-r1-tool-calling:latest", temperature = 0)

# Microsoft SQL Server Connection
db_host = "cmsnj1app01"
db_name = "daria_test"
db_user = "lliu"
db_password = "WelcometoMars!"
engine = sqlalchemy.create_engine(
    f"mssql+pyodbc://{db_user}:{db_password}@{db_host}/{db_name}?driver=ODBC+Driver+17+for+SQL+Server"
)

# Check database connection
with engine.connect() as conn:
    print("Database connection successful!")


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

metadata_path = "metadata.xlsx"
has_metadata = False
metadata_structure = None

try:
    # 尝试读取metadata文件
    metadata_structure = read_metadata(metadata_path)
    has_metadata = True
    print("Metadata loaded successfully.")
except FileNotFoundError:
    print(f"Metadata file {metadata_path} not found. Proceeding without metadata.")
except Exception as e:
    print(f"Error loading metadata: {str(e)}. Proceeding without metadata.")

db = SQLDatabase(engine)
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()
##[QuerySQLDatabaseTool(exec sql query), InfoSQLDatabaseTool(check schema and sample rows), 
## ListSQLDatabaseTool(list all tables), QuerySQLCheckerTool(double check if query before executing)]

# 根据metadata存在情况调整工具
if has_metadata:
    # 移除InfoSQLDatabaseTool（假设工具名称为"sql_db_info"）
    tools = [tool for tool in tools if getattr(tool, 'name', '') != "sql_db_schema"]
    
    # 添加自定义metadata工具
    @tool
    def view_db_attr(table_name):
        """Use this tool to check table schema using metadata"""
        return metadata_structure.get(table_name, "Table not found in metadata")
    
    tools.append(view_db_attr)
else:
    print("Using default SQL tools without metadata")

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

query_check_prompt = ChatPromptTemplate([("system", query_check_system), ("user", "{query}")])
query_check = query_check_prompt | llm

## no need since is already exist in the sqldatabasetoolkit
# @tool
# def check_query_tool(query: str) -> str:
#     """
#     Use this tool to double-check if your query is correct before executing it.
#     """
#     return query_check.invoke({"query": query}).content

# tools.append(check_query_tool)

## Query result checking
query_result_check_prompt = ChatPromptTemplate([("system", query_result_check_system), ("user", "{query_result}")])
query_result_check = query_result_check_prompt | llm

@tool
def check_result(query_result: str) -> str:
    """
    Use this tool to check the query result from the database to confirm it is not empty and is relevant.
    """
    return query_result_check.invoke(query_result).content

tools.append(check_result)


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

query_gen_prompt = ChatPromptTemplate.from_messages([("system", query_gen_system), ("placeholder", "{messages}")])
assistant_runnable = query_gen_prompt | llm.bind_tools(tools)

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

def _print_event(event: dict, _printed: set, max_length=1500):
    current_state = event.get("dialog_state")

    if current_state:
        print(f"Currently in: {current_state[-1]}")

    message = event.get("messages")

    if message:
        if isinstance(message, list):
            message = message[-1]

        if message.id not in _printed:
            msg_repr = message.pretty_repr(html=True)
            if len(msg_repr) > max_length:
                msg_repr = msg_repr[:max_length]

            print(msg_repr)

            _printed.add(message.id)

builder = StateGraph(State)
builder.add_node("assistant", Assistant(assistant_runnable))
builder.add_node("tools", create_tool_node_with_fallback(tools))

builder.set_entry_point("assistant")
builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: END})
builder.add_edge("tools", "assistant")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

_printed = set()
thread = {"configurable": {"thread_id": "4"}}

question = "what's the most common adverse effects? find people's mean age related to that AE"
## add lab table and query outliers

events = graph.stream({"messages": ("user", question)}, thread, stream_mode="values")

for event in events:
    _print_event(event, _printed)
