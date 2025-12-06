"""
Streamlit Dashboard for Token Usage Cost Analysis
Allows users to view cumulative costs by model/service and month
"""

import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os
from datetime import datetime

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Token Usage Cost Dashboard",
    page_icon="📊",
    layout="wide"
)

def get_db_connection():
    """
    Create a PostgreSQL database connection using credentials from .env file.
    """
    db_host = os.getenv('PG_HOST')
    db_port = os.getenv('PG_PORT', '5432')
    db_name = os.getenv('PG_DATABASE')
    db_user = os.getenv('PG_USER')
    db_password = os.getenv('PG_PASSWORD')
    
    # Validate required credentials
    if not all([db_host, db_port, db_name, db_user, db_password]):
        missing = [var for var, val in [
            ('PG_HOST', db_host),
            ('PG_PORT', db_port),
            ('PG_DATABASE', db_name),
            ('PG_USER', db_user),
            ('PG_PASSWORD', db_password)
        ] if not val]
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    
    # Create PostgreSQL connection string
    connection_string = f'postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}'
    
    try:
        engine = create_engine(connection_string)
        return engine
    except Exception as e:
        st.error(f"Error creating database connection: {e}")
        raise


@st.cache_data(ttl=300)  # Cache for 5 minutes
def get_available_models():
    """Get list of available models/services from the database."""
    engine = get_db_connection()
    try:
        query = text("""
            SELECT DISTINCT model_or_service 
            FROM workflow_node_executions_condensed_token_usage
            ORDER BY model_or_service
        """)
        df = pd.read_sql(query, engine)
        return df['model_or_service'].tolist()
    except Exception as e:
        st.error(f"Error fetching models: {e}")
        return []
    finally:
        engine.dispose()


@st.cache_data(ttl=300)  # Cache for 5 minutes
def get_available_months():
    """Get list of available months from the database."""
    engine = get_db_connection()
    try:
        # Try to get months from completed_at in workflow_node_executions table
        # Join with condensed_token_usage to get accurate dates
        query = text("""
            SELECT DISTINCT 
                DATE_TRUNC('month', wne.completed_at) as month
            FROM workflow_node_executions_condensed_token_usage ct
            JOIN workflow_node_executions wne ON ct.node_execution_id = wne.node_execution_id
            WHERE wne.completed_at IS NOT NULL
            ORDER BY month DESC
        """)
        df = pd.read_sql(query, engine)
        months = df['month'].tolist()
        
        return months
    except Exception as e:
        st.error(f"Error fetching months: {e}")
        return []
    finally:
        engine.dispose()


def get_all_models_costs(month=None):
    """
    Get cumulative costs for all models/services.
    For Semrush, calculates average calls/keywords per node_execution_id to avoid double-counting.
    
    Args:
        month: Month to filter by (datetime object) or None for overall cumulative
    
    Returns:
        DataFrame with cumulative cost data for all models
    """
    engine = get_db_connection()
    
    try:
        if month is None:
            # Overall cumulative query for all models
            query = text("""
                SELECT 
                    ct.model_or_service,
                    COUNT(*) as total_rows,
                    COUNT(DISTINCT ct.node_execution_id) as distinct_node_executions,
                    SUM(ct.input_tokens) as total_input_tokens,
                    SUM(ct.output_tokens) as total_output_tokens,
                    SUM(ct.reasoning_tokens) as total_reasoning_tokens,
                    SUM(ct.cached_input_tokens) as total_cached_input_tokens,
                    SUM(ct.input_cost) as total_input_cost,
                    SUM(ct.output_cost) as total_output_cost,
                    SUM(ct.cached_input_cost) as total_cached_input_cost,
                    SUM(ct.total_cost) as cumulative_total_cost,
                    -- For Semrush models, calculate average calls/keywords per node_execution_id
                    (SELECT COALESCE(SUM(avg_calls.call_count), 0)
                     FROM (
                         SELECT 
                             node_execution_id,
                             AVG(call_count)::INTEGER as call_count
                         FROM workflow_node_executions_condensed_token_usage
                         WHERE model_or_service = ct.model_or_service
                             AND call_count IS NOT NULL
                         GROUP BY node_execution_id
                     ) avg_calls
                    ) as total_calls,
                    (SELECT COALESCE(SUM(avg_keywords.keyword_count), 0)
                     FROM (
                         SELECT 
                             node_execution_id,
                             AVG(keyword_count)::INTEGER as keyword_count
                         FROM workflow_node_executions_condensed_token_usage
                         WHERE model_or_service = ct.model_or_service
                             AND keyword_count IS NOT NULL
                         GROUP BY node_execution_id
                     ) avg_keywords
                    ) as total_keywords
                FROM workflow_node_executions_condensed_token_usage ct
                GROUP BY ct.model_or_service
                ORDER BY SUM(ct.total_cost) DESC NULLS LAST, ct.model_or_service
            """)
            params = {}
        else:
            # Monthly cumulative query for all models - try to use completed_at
            query = text("""
                SELECT 
                    ct.model_or_service,
                    DATE_TRUNC('month', wne.completed_at) as month,
                    COUNT(*) as total_rows,
                    COUNT(DISTINCT ct.node_execution_id) as distinct_node_executions,
                    SUM(ct.input_tokens) as total_input_tokens,
                    SUM(ct.output_tokens) as total_output_tokens,
                    SUM(ct.reasoning_tokens) as total_reasoning_tokens,
                    SUM(ct.cached_input_tokens) as total_cached_input_tokens,
                    SUM(ct.input_cost) as total_input_cost,
                    SUM(ct.output_cost) as total_output_cost,
                    SUM(ct.cached_input_cost) as total_cached_input_cost,
                    SUM(ct.total_cost) as cumulative_total_cost,
                    -- For Semrush models, calculate average calls/keywords per node_execution_id
                    (SELECT COALESCE(SUM(avg_calls.call_count), 0)
                     FROM (
                         SELECT 
                             node_execution_id,
                             AVG(call_count)::INTEGER as call_count
                         FROM workflow_node_executions_condensed_token_usage
                         WHERE model_or_service = ct.model_or_service
                             AND call_count IS NOT NULL
                             AND node_execution_id IN (
                                 SELECT node_execution_id
                                 FROM workflow_node_executions
                                 WHERE DATE_TRUNC('month', completed_at) = :month
                             )
                         GROUP BY node_execution_id
                     ) avg_calls
                    ) as total_calls,
                    (SELECT COALESCE(SUM(avg_keywords.keyword_count), 0)
                     FROM (
                         SELECT 
                             node_execution_id,
                             AVG(keyword_count)::INTEGER as keyword_count
                         FROM workflow_node_executions_condensed_token_usage
                         WHERE model_or_service = ct.model_or_service
                             AND keyword_count IS NOT NULL
                             AND node_execution_id IN (
                                 SELECT node_execution_id
                                 FROM workflow_node_executions
                                 WHERE DATE_TRUNC('month', completed_at) = :month
                             )
                         GROUP BY node_execution_id
                     ) avg_keywords
                    ) as total_keywords
                FROM workflow_node_executions_condensed_token_usage ct
                JOIN workflow_node_executions wne ON ct.node_execution_id = wne.node_execution_id
                WHERE DATE_TRUNC('month', wne.completed_at) = :month
                GROUP BY ct.model_or_service, DATE_TRUNC('month', wne.completed_at)
                ORDER BY SUM(ct.total_cost) DESC NULLS LAST, ct.model_or_service
            """)
            params = {'month': month}
        
        df = pd.read_sql(query, engine, params=params)
        return df
    except Exception as e:
        st.error(f"Error fetching all models costs: {e}")
        return pd.DataFrame()
    finally:
        engine.dispose()


def get_cumulative_costs(model_or_service, month=None):
    """
    Get cumulative costs for a specific model/service and month.
    For Semrush, calculates average calls/keywords per node_execution_id to avoid double-counting.
    
    Args:
        model_or_service: Name of the model or service
        month: Month to filter by (datetime object) or None for overall cumulative
    
    Returns:
        DataFrame with cumulative cost data
    """
    engine = get_db_connection()
    is_semrush = 'SEMRUSH' in model_or_service.upper()
    
    try:
        if month is None:
            # Overall cumulative query
            if is_semrush:
                # For Semrush, use average per node_execution_id to avoid double-counting
                # We sum the averages (one per distinct node_execution_id)
                query = text("""
                    SELECT 
                        ct.model_or_service,
                        COUNT(*) as total_rows,
                        COUNT(DISTINCT ct.node_execution_id) as distinct_node_executions,
                        SUM(ct.input_tokens) as total_input_tokens,
                        SUM(ct.output_tokens) as total_output_tokens,
                        SUM(ct.reasoning_tokens) as total_reasoning_tokens,
                        SUM(ct.cached_input_tokens) as total_cached_input_tokens,
                        SUM(ct.input_cost) as total_input_cost,
                        SUM(ct.output_cost) as total_output_cost,
                        SUM(ct.cached_input_cost) as total_cached_input_cost,
                        SUM(ct.total_cost) as cumulative_total_cost,
                        COALESCE((
                            SELECT SUM(avg_calls.call_count)
                            FROM (
                                SELECT 
                                    node_execution_id,
                                    AVG(call_count)::INTEGER as call_count
                                FROM workflow_node_executions_condensed_token_usage
                                WHERE model_or_service = :model_or_service
                                    AND call_count IS NOT NULL
                                GROUP BY node_execution_id
                            ) avg_calls
                        ), 0) as total_calls,
                        COALESCE((
                            SELECT SUM(avg_keywords.keyword_count)
                            FROM (
                                SELECT 
                                    node_execution_id,
                                    AVG(keyword_count)::INTEGER as keyword_count
                                FROM workflow_node_executions_condensed_token_usage
                                WHERE model_or_service = :model_or_service
                                    AND keyword_count IS NOT NULL
                                GROUP BY node_execution_id
                            ) avg_keywords
                        ), 0) as total_keywords
                    FROM workflow_node_executions_condensed_token_usage ct
                    WHERE ct.model_or_service = :model_or_service
                    GROUP BY ct.model_or_service
                """)
            else:
                query = text("""
                    SELECT 
                        ct.model_or_service,
                        COUNT(*) as total_rows,
                        SUM(ct.input_tokens) as total_input_tokens,
                        SUM(ct.output_tokens) as total_output_tokens,
                        SUM(ct.reasoning_tokens) as total_reasoning_tokens,
                        SUM(ct.cached_input_tokens) as total_cached_input_tokens,
                        SUM(ct.input_cost) as total_input_cost,
                        SUM(ct.output_cost) as total_output_cost,
                        SUM(ct.cached_input_cost) as total_cached_input_cost,
                        SUM(ct.total_cost) as cumulative_total_cost
                    FROM workflow_node_executions_condensed_token_usage ct
                    WHERE ct.model_or_service = :model_or_service
                    GROUP BY ct.model_or_service
                """)
            params = {'model_or_service': model_or_service}
        else:
            # Monthly cumulative query - try to use completed_at from workflow_node_executions
            if is_semrush:
                query = text("""
                    SELECT 
                        ct.model_or_service,
                        DATE_TRUNC('month', wne.completed_at) as month,
                        COUNT(*) as total_rows,
                        COUNT(DISTINCT ct.node_execution_id) as distinct_node_executions,
                        SUM(ct.input_tokens) as total_input_tokens,
                        SUM(ct.output_tokens) as total_output_tokens,
                        SUM(ct.reasoning_tokens) as total_reasoning_tokens,
                        SUM(ct.cached_input_tokens) as total_cached_input_tokens,
                        SUM(ct.input_cost) as total_input_cost,
                        SUM(ct.output_cost) as total_output_cost,
                        SUM(ct.cached_input_cost) as total_cached_input_cost,
                        SUM(ct.total_cost) as cumulative_total_cost,
                        COALESCE((
                            SELECT SUM(avg_calls.call_count)
                            FROM (
                                SELECT 
                                    node_execution_id,
                                    AVG(call_count)::INTEGER as call_count
                                FROM workflow_node_executions_condensed_token_usage
                                WHERE model_or_service = :model_or_service
                                    AND call_count IS NOT NULL
                                    AND node_execution_id IN (
                                        SELECT node_execution_id
                                        FROM workflow_node_executions
                                        WHERE DATE_TRUNC('month', completed_at) = :month
                                    )
                                GROUP BY node_execution_id
                            ) avg_calls
                        ), 0) as total_calls,
                        COALESCE((
                            SELECT SUM(avg_keywords.keyword_count)
                            FROM (
                                SELECT 
                                    node_execution_id,
                                    AVG(keyword_count)::INTEGER as keyword_count
                                FROM workflow_node_executions_condensed_token_usage
                                WHERE model_or_service = :model_or_service
                                    AND keyword_count IS NOT NULL
                                    AND node_execution_id IN (
                                        SELECT node_execution_id
                                        FROM workflow_node_executions
                                        WHERE DATE_TRUNC('month', completed_at) = :month
                                    )
                                GROUP BY node_execution_id
                            ) avg_keywords
                        ), 0) as total_keywords
                    FROM workflow_node_executions_condensed_token_usage ct
                    JOIN workflow_node_executions wne ON ct.node_execution_id = wne.node_execution_id
                    WHERE ct.model_or_service = :model_or_service
                        AND DATE_TRUNC('month', wne.completed_at) = :month
                    GROUP BY ct.model_or_service, DATE_TRUNC('month', wne.completed_at)
                """)
            else:
                query = text("""
                    SELECT 
                        ct.model_or_service,
                        DATE_TRUNC('month', wne.completed_at) as month,
                        COUNT(*) as total_rows,
                        SUM(ct.input_tokens) as total_input_tokens,
                        SUM(ct.output_tokens) as total_output_tokens,
                        SUM(ct.reasoning_tokens) as total_reasoning_tokens,
                        SUM(ct.cached_input_tokens) as total_cached_input_tokens,
                        SUM(ct.input_cost) as total_input_cost,
                        SUM(ct.output_cost) as total_output_cost,
                        SUM(ct.cached_input_cost) as total_cached_input_cost,
                        SUM(ct.total_cost) as cumulative_total_cost
                    FROM workflow_node_executions_condensed_token_usage ct
                    JOIN workflow_node_executions wne ON ct.node_execution_id = wne.node_execution_id
                    WHERE ct.model_or_service = :model_or_service
                        AND DATE_TRUNC('month', wne.completed_at) = :month
                    GROUP BY ct.model_or_service, DATE_TRUNC('month', wne.completed_at)
                """)
            params = {'model_or_service': model_or_service, 'month': month}
        
        df = pd.read_sql(query, engine, params=params)
        return df
    except Exception as e:
        st.error(f"Error fetching cumulative costs: {e}")
        return pd.DataFrame()
    finally:
        engine.dispose()


def main():
    st.title("📊 Token Usage Cost Dashboard")
    st.caption("View cumulative costs by model/service and time period")
    
    # Get available models and months
    try:
        models = get_available_models()
        months = get_available_months()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()
    
    if not models:
        st.warning("No models found in the database. Please ensure data has been loaded.")
        st.stop()
    
    # Sidebar for filters
    with st.sidebar:
        st.subheader("Filters")
        
        # Model selection - add "All" option at the beginning
        model_options = ["All Models and Services"] + models
        selected_model = st.selectbox(
            "Select Model/Service",
            options=model_options,
            index=0
        )
        
        # Month selection
        st.subheader("Time Period")
        time_period = st.radio(
            "Select time period",
            options=["Overall Cumulative", "Specific Month"],
            index=0
        )
        
        selected_month = None
        if time_period == "Specific Month":
            if not months:
                st.warning("No months found in the database.")
            else:
                # Format months for display
                month_options = ["Overall Cumulative"] + [
                    month.strftime("%B %Y") if isinstance(month, datetime) else str(month)
                    for month in months
                ]
                selected_month_str = st.selectbox(
                    "Select Month",
                    options=month_options[1:],  # Exclude "Overall Cumulative" from dropdown
                    index=0
                )
                # Find the matching month object
                for month in months:
                    if isinstance(month, datetime):
                        if month.strftime("%B %Y") == selected_month_str:
                            selected_month = month
                            break
                    else:
                        if str(month) == selected_month_str:
                            selected_month = month
                            break
    
    # Main content area
    st.subheader("Cost Analysis")
    
    # Display selected filters
    col1, col2 = st.columns(2)
    with col1:
        st.caption("**Model/Service:**")
        st.write(selected_model)
    with col2:
        st.caption("**Time Period:**")
        if time_period == "Overall Cumulative":
            st.write("All Time")
        else:
            if selected_month:
                st.write(selected_month.strftime("%B %Y") if isinstance(selected_month, datetime) else str(selected_month))
    
    # Fetch and display data - center the button and make it smaller
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        fetch_button = st.button("Fetch Data", type="primary", use_container_width=True)
    
    if fetch_button:
        with st.spinner("Loading data..."):
            # Check if "All" is selected
            if selected_model == "All Models and Services":
                df = get_all_models_costs(selected_month)
            else:
                df = get_cumulative_costs(selected_model, selected_month)
            
            if df.empty:
                if selected_model == "All Models and Services":
                    st.warning("No data found in the selected time period.")
                else:
                    st.warning(f"No data found for {selected_model} in the selected time period.")
            else:
                # Check if showing all models or single model
                show_all_models = selected_model == "All Models and Services"
                
                if show_all_models:
                    # Display table for all models
                    st.markdown("#### Cost Summary by Model/Service")
                    
                    # Format the DataFrame for display
                    display_df = df.copy()
                    
                    # Format numeric columns
                    numeric_cols = [
                        'total_input_cost', 'total_output_cost', 'total_cached_input_cost', 
                        'cumulative_total_cost'
                    ]
                    for col in numeric_cols:
                        if col in display_df.columns:
                            display_df[col] = display_df[col].apply(
                                lambda x: f"${x:,.2f}" if pd.notna(x) and x is not None else "N/A"
                            )
                    
                    # Format integer columns
                    int_cols = [
                        'total_rows', 'total_input_tokens', 'total_output_tokens', 
                        'total_reasoning_tokens', 'total_cached_input_tokens', 'total_calls', 'total_keywords'
                    ]
                    for col in int_cols:
                        if col in display_df.columns:
                            display_df[col] = display_df[col].apply(
                                lambda x: f"{int(x):,}" if pd.notna(x) and x is not None else "0"
                            )
                    
                    # Format month column if present
                    if 'month' in display_df.columns:
                        display_df['month'] = display_df['month'].apply(
                            lambda x: x.strftime("%B %Y") if isinstance(x, datetime) else str(x)
                        )
                    
                    # Select columns to display in order: model, cost, input, output, keyword
                    display_columns = []
                    
                    # Add month first if present
                    if 'month' in display_df.columns:
                        display_columns.append('month')
                    
                    # Core columns in specified order
                    display_columns.append('model_or_service')
                    display_columns.append('cumulative_total_cost')
                    
                    # Add input and output tokens
                    if 'total_input_tokens' in display_df.columns:
                        display_columns.append('total_input_tokens')
                    if 'total_output_tokens' in display_df.columns:
                        display_columns.append('total_output_tokens')
                    
                    # Add keyword (for Semrush)
                    if 'total_keywords' in display_df.columns:
                        display_columns.append('total_keywords')
                    
                    # Add calls (for Semrush) after keywords
                    if 'total_calls' in display_df.columns:
                        display_columns.append('total_calls')
                    
                    # Only include columns that exist
                    display_columns = [col for col in display_columns if col in display_df.columns]
                    
                    # Display the table
                    st.dataframe(display_df[display_columns], use_container_width=True)
                    
                    # Show summary
                    st.markdown("#### Summary")
                    total_cost_all = df['cumulative_total_cost'].sum()
                    total_rows_all = df['total_rows'].sum()
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Models/Services", len(df))
                    with col2:
                        st.metric("Total Cost (All)", f"${total_cost_all:,.2f}" if pd.notna(total_cost_all) else "N/A")
                    with col3:
                        st.metric("Total Rows (All)", f"{int(total_rows_all):,}")
                else:
                    # Single model display (existing logic)
                    # Format the DataFrame for display
                    display_df = df.copy()
                    
                    # Format numeric columns
                    numeric_cols = [
                        'total_input_cost', 'total_output_cost', 'total_cached_input_cost', 
                        'cumulative_total_cost'
                    ]
                    for col in numeric_cols:
                        if col in display_df.columns:
                            display_df[col] = display_df[col].apply(
                                lambda x: f"${x:,.6f}" if pd.notna(x) and x is not None else "N/A"
                            )
                    
                    # Format integer columns
                    int_cols = [
                        'total_rows', 'total_input_tokens', 'total_output_tokens', 
                        'total_reasoning_tokens', 'total_cached_input_tokens'
                    ]
                    for col in int_cols:
                        if col in display_df.columns:
                            display_df[col] = display_df[col].apply(
                                lambda x: f"{int(x):,}" if pd.notna(x) and x is not None else "0"
                            )
                    
                    # Format month column if present
                    if 'month' in display_df.columns:
                        display_df['month'] = display_df['month'].apply(
                            lambda x: x.strftime("%B %Y") if isinstance(x, datetime) else str(x)
                        )
                    
                    # Display the table
                    st.dataframe(display_df, use_container_width=True)
                    
                    # Display summary metrics (only for single model view)
                    st.markdown("#### Summary Metrics")
                    if not df.empty:
                        row = df.iloc[0]
                        is_semrush = 'SEMRUSH' in selected_model.upper()
                        
                        if is_semrush:
                            # For Semrush, show calls and keywords
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                total_cost = row.get('cumulative_total_cost', 0)
                                if pd.notna(total_cost) and total_cost is not None:
                                    st.metric("Total Cost", f"${total_cost:,.2f}")
                                else:
                                    st.metric("Total Cost", "N/A")
                            
                            with col2:
                                total_rows = row.get('total_rows', 0)
                                st.metric("Total Rows", f"{int(total_rows):,}")
                            
                            with col3:
                                total_calls = row.get('total_calls', 0)
                                if pd.notna(total_calls) and total_calls is not None:
                                    st.metric("Total Calls", f"{int(total_calls):,}")
                                else:
                                    st.metric("Total Calls", "0")
                            
                            with col4:
                                total_keywords = row.get('total_keywords', 0)
                                if pd.notna(total_keywords) and total_keywords is not None:
                                    st.metric("Total Keywords", f"{int(total_keywords):,}")
                                else:
                                    st.metric("Total Keywords", "0")
                        else:
                            # For other models, show token metrics
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                total_cost = row.get('cumulative_total_cost', 0)
                                if pd.notna(total_cost) and total_cost is not None:
                                    st.metric("Total Cost", f"${total_cost:,.2f}")
                                else:
                                    st.metric("Total Cost", "N/A")
                            
                            with col2:
                                total_rows = row.get('total_rows', 0)
                                st.metric("Total Rows", f"{int(total_rows):,}")
                            
                            with col3:
                                total_input = row.get('total_input_tokens', 0)
                                st.metric("Total Input Tokens", f"{int(total_input):,}")
                            
                            with col4:
                                total_output = row.get('total_output_tokens', 0)
                                st.metric("Total Output Tokens", f"{int(total_output):,}")


if __name__ == "__main__":
    main()

