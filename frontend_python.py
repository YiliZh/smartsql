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
from config import Config


# Use API key from config.py
from config import OPENAI_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


code_check_system = """
ROLE:
You are an expert in Python programming with a specialization in data analysis for clinical trials. Your expertise includes pandas, NumPy, and other libraries commonly used in clinical trial data analysis.

GOAL:
Thoroughly review Python code for common mistakes and ensure it adheres to best practices for working with clinical trial data. Specifically, focus on:

- **Data Integrity:** Avoiding chained indexing in pandas to prevent `SettingWithCopy` warnings, ensuring data modifications are consistent.
- **Safe Assignment Practices:** Recommending explicit assignment over `inplace=True` to preserve clarity and reproducibility.
- **Handling Missing Data:** Ensuring proper handling of missing values, particularly for clinical trial datasets, using `np.nan` and methods like `fillna` or `dropna` as appropriate.
- **Correct Indexing:** Using `.loc` and `.iloc` accurately for robust DataFrame slicing.
- **Data Type Consistency:** Preventing unintended data type conversions by using `astype` explicitly.
- **Shape and Dimension Validation:** Verifying that data shapes and dimensions match the requirements of operations like statistical tests or feature engineering.
- **Broadcasting:** Ensuring proper syntax for NumPy broadcasting, particularly in operations involving grouped clinical trial data.
- **Efficiency:** Prioritizing vectorized operations over loops to handle large-scale trial datasets efficiently.
- **Datetime Handling:** Managing clinical timelines with precise datetime conversion and operations.
- **Memory Management:** Avoiding unnecessary data copies unless deep copies are explicitly required for safe analysis.

AFTER ANALYSIS:
- If issues are identified, rewrite the code following these principles and explain the corrections.
- If the code is error-free, reproduce it as-is and confirm its validity.
"""

code_result_check_system = """You are evaluating the result of a pandas or NumPy operation.
- Check that the result is not empty (e.g., the DataFrame or array contains data).
- If it is empty, instruct the system to retry the operation!"""


code_gen_system = """
ROLE:
You are a Python expert specializing in clinical trial data analysis. Your expertise includes designing efficient, accurate pandas or NumPy commands tailored to the unique needs of clinical trial datasets.

GOAL:
Given a user query, generate precise pandas or NumPy code to answer clinical trial-related questions, then verify its accuracy and correctness before execution.

INSTRUCTIONS:
1. **Understand the Query:** Ensure the code directly addresses the clinical trial context (e.g., patient demographics, adverse event trends, time-to-event analyses).
2. **Design the Code:**
   - Use robust and scalable commands optimized for clinical trial data structures.
   - Always explicitly reference relevant columns (e.g., treatment group, time points, outcomes).
   - Use filters or conditions based on the query's focus (e.g., "patients over 65 in Group A").
3. **Validate the Code:**
   - Avoid assumptions about column names or structures unless explicitly defined.
   - Use `.loc`, `.iloc`, or vectorized operations to handle data safely and efficiently.
   - Verify syntax and ensure compatibility with operations like `groupby`, `pivot`, or `merge` commonly used in clinical trial data.
4. **Review Results:**
   - Ensure outputs are relevant, non-empty, and logically consistent with clinical trial expectations.
   - Highlight key findings, such as statistical summaries, patient counts, or event rates.
   - Use appropriate statistical functions (e.g., `mean`, `std`, `median`) and datetime handling for longitudinal data.

POST-EXECUTION:
- If the query cannot be resolved due to missing data or unclear specifications, explain the limitations clearly and suggest refinements.
- Do not modify the dataset (e.g., no dropping columns or rows) without explicit instruction.
- If the data output is expected to be complex or large, focus on a limited subset of the data (e.g., top 5 rows, or a summary), and present the result in an easily interpretable format.
"""

executed_code_log = []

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
    Output is the column names with their data types.
    """
    # Retrieve the DataFrame from globals
    df = globals().get(df_str)
    if df is None:
        return f"Error: DataFrame '{df_str}' not found in global scope."

    # Check if the object is a valid pandas DataFrame
    if not isinstance(df, pd.DataFrame):
        return f"Error: '{df_str}' is not a pandas DataFrame."

    # Return column names with their data types
    return df.dtypes.to_string()


class DataFrameInfoToolInput(BaseModel):
    df_str: str = Field(..., description="Name of the DataFrame to inspect.")


@tool(args_schema=DataFrameInfoToolInput)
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


class PythonREPL:
    """Simulates a standalone Python REPL."""

    def __init__(self):
        pass        

    def run(self, command: str) -> str:
        """Run command and returns anything printed."""
        # sys.stderr.write("EXECUTING PYTHON CODE:\n---\n" + command + "\n---\n")
        old_stdout = sys.stdout
        sys.stdout = mystdout = StringIO()
        try:
            # Check if the command is an expression
            result = eval(command, globals())
            sys.stdout = old_stdout
            return str(result)
        except SyntaxError:
            # If not an expression, execute it
            try:
                exec(command, globals())
                sys.stdout = old_stdout
                return mystdout.getvalue()
            except Exception as e:
                sys.stdout = old_stdout
                return str(e)
        except Exception as e:
            sys.stdout = old_stdout
            return str(e)
    
@tool
def python_exec_tool(code):
    """
    A Python shell. Use this to execute python commands. Input should be a valid python command.
        If you expect output it should be printed out.

    Example usage:
    - Valid command: `print(2 + 2)`
    - Invalid command: `2 + ` (will prompt error)
    """
    result = PythonREPL().run(code)
    executed_code_log.append([code])  # Append to history
    return result

code_check_prompt = ChatPromptTemplate.from_messages([("system", code_check_system),
                                        "user", "{code}"])
code_check = code_check_prompt | llm


@tool
def check_code_tool(code: str) -> str:
  """
  Use this tool to double check if your code is correct before excuting it.
  """
  return code_check.invoke({"code": code}).content

tools = [list_available_dataframes, get_dataframe_info, python_exec_tool, check_code_tool]

code_result_check_prompt = ChatPromptTemplate.from_messages([("system", code_result_check_system),
                                             ("user","{code_result}")])
code_result_check = code_result_check_prompt | llm

@tool
def check_result(code_result: str) -> str:
  """
  Use this tool to check the query result form the databse to confirm it is not empty and is relevant.
  """
  return code_result_check.invoke(code_result).content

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

query_gen_prompt = ChatPromptTemplate.from_messages([("system", code_gen_system),
                                                     ("placeholder", "{messages}")])
assistant_runnable = query_gen_prompt | llm.bind_tools(tools)

def handle_tool_error(state) -> dict:
  error = state.get("error")
  tool_calls = state["messages"][-1].tool_calls

  return {"messages": [
      ToolMessage(content=f"Error: {repr(error)}\n please fix your mistake",
                  tool_call_id=tc[id])
      for tc in tool_calls]
          }

def create_tool_node_with_fallback(tools: list) -> dict:
  return ToolNode(tools).with_fallbacks(
      [RunnableLambda(handle_tool_error)], exception_key="error"
  )


def _print_event(event: dict, _printed: set, max_length=1500):

  current_state = event.get("dialog_state")

#   if current_state:
#     print(f"Currently in: {current_state[-1]}")

  if current_state and current_state[-1] == "END":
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

import streamlit as st
import tempfile
from config import Config
import os
import pyreadr

builder = StateGraph(State)
builder.add_node("assistant", Assistant(assistant_runnable))
builder.add_node("tools", create_tool_node_with_fallback(tools))

builder.set_entry_point("assistant")
builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: END})
builder.add_edge("tools", "assistant")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# Title
st.markdown(
    """
    <h2 style ='color: black;'>
    Dynamic Multi-Dataset Dashboard with LLM Interaction
    </h2>
    """,
    unsafe_allow_html=True
)


#@st.cache_data
def load_data(uploaded_files):
    """
    Read CSV, RDS or SAS7BDAT files from the uploaded files into DataFrames,
    return them in a dict:
        { base_filename: DataFrame, ... }

    If a file ends with .csv:
      - Read via pd.read_csv()
    If a file ends with .rds:
      - Read via pyreadr.read_r()
    If a file ends with .sas7bdat:
      - Read via pd.read_sas()
    """
    if not uploaded_files:
        return {}

    datasets = {}
    for uploaded_file in uploaded_files:
        try:
            # Get the file name (minus path) and extension
            base_name, ext = os.path.splitext(uploaded_file.name)
            ext = ext.lower().strip()

            # Read the file based on extension
            if ext == ".csv":
                df = pd.read_csv(uploaded_file)

            elif ext == ".rds":
                # Save the uploaded file to a temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".rds") as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_file_path = temp_file.name

                # Read the RDS file using pyreadr
                read_results = pyreadr.read_r(temp_file_path)
                os.unlink(temp_file_path)  # Remove the temporary file
                # If the RDS has a single dataframe, it's typically under the None key
                df = read_results[None]

            elif ext == ".sas7bdat":
                with tempfile.NamedTemporaryFile(delete=False, suffix=".sas7bdat") as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_file_path = temp_file.name
                df = pd.read_sas(temp_file_path, encoding="utf-8")
        
            else:
                st.error(f"Unsupported file type: {ext}")
                continue

            # Store in the global environment (for your LLM tools if needed)
            globals()[base_name] = df

            # Also store in the dictionary for direct access
            datasets[base_name] = df

            #st.write(f"Loaded dataset '{base_name}' with shape {df.shape}")
        except Exception as e:
            st.error(f"Error loading file {uploaded_file.name}: {e}")

    return datasets

# ---------------------------------------------
# SIDEBAR
# ---------------------------------------------
with st.sidebar:
    st.header("Data Upload")
    uploaded_files = st.file_uploader(
        "Upload your datasets (CSV/RDS):",
        type=["csv", "rds", "sas7bdat"],
        accept_multiple_files=True,
    )
    # Load the datasets (if any) into global scope
    datasets = load_data(uploaded_files) if uploaded_files else {}
    #print("data within env", list_available_dataframes.invoke({}))

    # Chat Panel
    st.header("Chat Panel")
    st.write("Ask questions about your uploaded dataset.")
    question = st.text_area("Enter your question about the dataset:")
    if st.button("Submit"):
        if not question.strip():
            st.error("Please enter a valid question!")
        elif not datasets:
            st.error("Please upload at least one dataset!")
        else:
            st.session_state.setdefault("messages", [])
            st.session_state.messages.append(("user", question))
            thread = {"configurable": {"thread_id": "4"}}

            try:
                # Replace this with actual LLM graph interaction logic
                events = list(graph.stream({"messages": st.session_state.messages}, thread, stream_mode="values"))
                results = []

                if events:
                    # Collect the outputs
                    event = events[-1]
                    message = event.get("messages")
                    if message:
                        if isinstance(message, list) and isinstance(message[-1], AIMessage):
                            # Extract the content from the AIMessage object
                            assistant_response = message[-1].content
                            # Append assistant's response to session
                            st.session_state.messages.append(("assistant", assistant_response))

                            # Display Latest Result
                            with st.container():
                                st.subheader("Latest Result")
                                st.markdown(assistant_response, unsafe_allow_html=True)
                        else:
                            st.warning("No valid response received from the LLM. Please try again.")
            except Exception as e:
                st.error(f"Error while querying the LLM: {str(e)}")
            # Display code
            st.subheader("Last Python Code Executed by the LLM")
            if executed_code_log and executed_code_log[-1]:
                st.write(executed_code_log[-1])
            else:
                st.write("No Python code has been executed yet.")

            # Display the conversation
            st.subheader("Conversation History")
            for role, content in st.session_state.messages:
                if role == "user":
                    st.write(f"**You:** {content}")
                else:
                    st.write(f"**Assistant:** {content}")


# ---------------------------------------------
# MAIN PAGE
# ---------------------------------------------
st.subheader("Choose a dataset for interaction:")
selected_dataset = st.selectbox("Select a dataset:", options=list(datasets.keys()))

# Once chosen, show data preview and so on
if selected_dataset:
    data = datasets[selected_dataset]
    st.subheader(f"Dataset Preview: {selected_dataset}")
    st.dataframe(data.head())

    # Metrics
    st.subheader("Metrics")
    numeric_columns = data.select_dtypes(include=["int64", "float64"]).columns
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", len(data))
    with col2:
        st.metric("Columns", len(data.columns))
    with col3:
        st.metric("Numeric Columns", len(numeric_columns))


    # Visualizations
    st.subheader("Visualizations")
    col1, col2 = st.columns(2)
    # Create columns for bar plot and scatter plot、
    with col1:
        st.subheader("Bar Plot")
        x_axis = st.selectbox("Select X-axis for chart:", options=data.columns)
        numeric_y_axis = list(data.select_dtypes(include=["int64", "float64"]).columns)
        y_axis = st.selectbox("Select Y-axis for chart (numeric only):", options=[None] + numeric_y_axis)

        if x_axis and y_axis:
            st.bar_chart(data[[x_axis, y_axis]].groupby(x_axis).mean())
        elif x_axis:
            st.bar_chart(data[x_axis].value_counts())

    with col2:
        if len(numeric_columns) >= 2:
            st.subheader("Scatter Plot")
            scatter_x = st.selectbox("X-axis for scatter plot:", options=numeric_columns)
            scatter_y = st.selectbox("Y-axis for scatter plot:", options=numeric_columns)
            st.scatter_chart(data[[scatter_x, scatter_y]])

else:
    st.write("Please select a data source to continue.")

    
st.sidebar.header("Help")
st.sidebar.write("""
- Upload multiple CSV/RDS/SAS7BDAT datasets in the sidebar.
- Use the Chat Panel below it to interact with your dataset.
- On the main panel, select a dataset from the dropdown for preview & visualizations.
""")
