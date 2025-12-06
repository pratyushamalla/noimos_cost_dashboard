"""
Script to fetch data from workflow_node_executions table in Cloud SQL database.
Database connection details are read from .env file.
Extracts model usage and token information from output_data JSON.
"""

import os
import json
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pandas as pd

# Load environment variables from .env file
load_dotenv()

#Pricing per million tokens in dollars
GROK_4_FAST_NON_REASONING_PRICING_INPUT = 0.2 
GROK_4_FAST_NON_REASONING_PRICING_OUTPUT = 0.5
GROK_4_FAST_REASONING_PRICING_INPUT = 0.2
GROK_4_FAST_REASONING_PRICING_OUTPUT = 0.5
GEMINI_2_5_FLASH_LITE_PRICING_INPUT = 0.1
GEMINI_2_5_FLASH_LITE_PRICING_INPUT_CACHED = 0.01
GEMINI_2_5_FLASH_LITE_PRICING_OUTPUT = 0.4
GEMINI_2_5_FLASH_PRICING_INPUT = 0.3
GEMINI_2_5_FLASH_PRICING_INPUT_CACHED = 0.03
GEMINI_2_5_FLASH_PRICING_OUTPUT = 2.5
GEMINI_2_5_PRO_PRICING_INPUT = 1.25
GEMINI_2_5_PRO_PRICING_INPUT_CACHED = 0.125
GEMINI_2_5_PRO_PRICING_OUTPUT = 10
GEMINI_3_PRO_PRICING_INPUT = 2
GEMINI_3_PRO_PRICING_INPUT_CACHED = 0.2
GEMINI_3_PRO_PRICING_OUTPUT = 12
GEMINI_2_5_FLASH_IMAGE_INPUT = 0.15
GEMINI_2_5_FLASH_OUTPUT_TEXT = 0.6
GEMINI_2_5_FLASH_OUTPUT_IMAGE = 30

def get_db_connection():
    """
    Create a PostgreSQL database connection using credentials from .env file.
    Reads PG_USER, PG_PASSWORD, PG_HOST, PG_PORT, and PG_DATABASE from .env
    """
    # Read database credentials from .env (using PG_ prefix)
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
        print(f"Error creating database connection: {e}")
        raise


def get_workflow_node_executions(limit=None):
    """
    Fetch data from workflow_node_executions table.
    Returns a pandas DataFrame.
    
    Args:
        limit: Number of rows to fetch (None for all rows)
    """
    engine = get_db_connection()
    
    try:
        # Fetch rows from the table
        # Also get functionName and endpoint to track API calls
        if limit is not None:
            query = text("""
                SELECT node_execution_id, output_data, completed_at, function_name, endpoint, http_method, http_status_code 
                FROM workflow_node_executions 
                LIMIT :limit
            """)
            df = pd.read_sql(query, engine, params={'limit': limit})
        else:
            query = text("""
                SELECT node_execution_id, output_data, completed_at, function_name, endpoint, http_method, http_status_code 
                FROM workflow_node_executions
            """)
            df = pd.read_sql(query, engine)
        
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        raise
    finally:
        engine.dispose()


def extract_model_usage_from_output_data(output_data, node_execution_id):
    """
    Extract model usage information from output_data JSON.
    Looks for totalTokenUsageByModel structure or other token usage patterns.
    
    Args:
        output_data: JSON string or dict containing output data
        node_execution_id: The node execution ID for this row
        
    Returns:
        List of dictionaries with model usage information
    """
    model_usage_rows = []
    
    if output_data is None:
        return model_usage_rows
    
    # Parse JSON if it's a string
    if isinstance(output_data, str):
        try:
            data = json.loads(output_data)
        except json.JSONDecodeError:
            print(f"Warning: Could not parse output_data JSON for node_execution_id {node_execution_id}")
            return model_usage_rows
    else:
        data = output_data
    
    # Check for totalTokenUsageByModel (preferred structure)
    if isinstance(data, dict) and 'totalTokenUsageByModel' in data:
        total_token_usage = data['totalTokenUsageByModel']
        if isinstance(total_token_usage, dict):
            for model_name, usage_info in total_token_usage.items():
                if isinstance(usage_info, dict):
                    call_count = usage_info.get('callCount', 1)
                    input_tokens = usage_info.get('inputTokens', 0)
                    output_tokens = usage_info.get('outputTokens', 0)
                    reasoning_tokens = usage_info.get('reasoningTokens', 0)
                    cached_input_tokens = usage_info.get('cachedInputTokens', 0)
                    
                    # If callCount > 1, divide tokens by callCount to get per-call usage
                    # Then create one row per call
                    if call_count > 1:
                        per_call_input = input_tokens // call_count if call_count > 0 else 0
                        per_call_output = output_tokens // call_count if call_count > 0 else 0
                        per_call_reasoning = reasoning_tokens // call_count if call_count > 0 else 0
                        per_call_cached_input = cached_input_tokens // call_count if call_count > 0 else 0
                        # Create one row for each call
                        for _ in range(call_count):
                            model_usage_rows.append({
                                'node_execution_id': node_execution_id,
                                'model_or_service': model_name,
                                'input_tokens': per_call_input,
                                'output_tokens': per_call_output,
                                'reasoning_tokens': per_call_reasoning,
                                'cached_input_tokens': per_call_cached_input
                            })
                    else:
                        # Single call, create one row
                        model_usage_rows.append({
                            'node_execution_id': node_execution_id,
                            'model_or_service': model_name,
                            'input_tokens': input_tokens,
                            'output_tokens': output_tokens,
                            'reasoning_tokens': reasoning_tokens,
                            'cached_input_tokens': cached_input_tokens
                        })
    
    # Fallback: Check for tokenUsage at root level (single model usage)
    elif isinstance(data, dict) and 'tokenUsage' in data:
        token_usage = data['tokenUsage']
        model_name = data.get('model', 'unknown')
        if isinstance(token_usage, dict):
            model_usage_rows.append({
                'node_execution_id': node_execution_id,
                'model_or_service': model_name,
                'input_tokens': token_usage.get('inputTokens', token_usage.get('prompt', 0)),
                'output_tokens': token_usage.get('outputTokens', token_usage.get('completion', 0)),
                'reasoning_tokens': token_usage.get('reasoningTokens', 0),
                'cached_input_tokens': token_usage.get('cachedInputTokens', 0)
            })
    
    # Fallback: Check for tokens structure (alternative format)
    elif isinstance(data, dict) and 'tokens' in data:
        tokens = data['tokens']
        model_name = data.get('model', 'unknown')
        if isinstance(tokens, dict):
            model_usage_rows.append({
                'node_execution_id': node_execution_id,
                'model_or_service': model_name,
                'input_tokens': tokens.get('prompt', 0),
                'output_tokens': tokens.get('completion', 0),
                'reasoning_tokens': tokens.get('reasoning', 0),
                'cached_input_tokens': tokens.get('cachedInput', tokens.get('cached_input', 0))
            })
    
    # Recursive search: if output_data is a nested structure, search recursively
    elif isinstance(data, dict) or isinstance(data, list):
        # Search for token usage patterns in nested structures
        def search_nested(obj, path=[]):
            if isinstance(obj, dict):
                # Check for totalTokenUsageByModel
                if 'totalTokenUsageByModel' in obj:
                    total_token_usage = obj['totalTokenUsageByModel']
                    if isinstance(total_token_usage, dict):
                        for model_name, usage_info in total_token_usage.items():
                            if isinstance(usage_info, dict):
                                call_count = usage_info.get('callCount', 1)
                                input_tokens = usage_info.get('inputTokens', 0)
                                output_tokens = usage_info.get('outputTokens', 0)
                                reasoning_tokens = usage_info.get('reasoningTokens', 0)
                                cached_input_tokens = usage_info.get('cachedInputTokens', 0)
                                
                                # If callCount > 1, divide tokens by callCount to get per-call usage
                                # Then create one row per call
                                if call_count > 1:
                                    per_call_input = input_tokens // call_count if call_count > 0 else 0
                                    per_call_output = output_tokens // call_count if call_count > 0 else 0
                                    per_call_reasoning = reasoning_tokens // call_count if call_count > 0 else 0
                                    per_call_cached_input = cached_input_tokens // call_count if call_count > 0 else 0
                                    # Create one row for each call
                                    for _ in range(call_count):
                                        model_usage_rows.append({
                                            'node_execution_id': node_execution_id,
                                            'model_or_service': model_name,
                                            'input_tokens': per_call_input,
                                            'output_tokens': per_call_output,
                                            'reasoning_tokens': per_call_reasoning,
                                            'cached_input_tokens': per_call_cached_input
                                        })
                                else:
                                    # Single call, create one row
                                    model_usage_rows.append({
                                        'node_execution_id': node_execution_id,
                                        'model_or_service': model_name,
                                        'input_tokens': input_tokens,
                                        'output_tokens': output_tokens,
                                        'reasoning_tokens': reasoning_tokens,
                                        'cached_input_tokens': cached_input_tokens
                                    })
                
                # Check for tokenUsage in nested structures
                if 'tokenUsage' in obj:
                    token_usage = obj['tokenUsage']
                    model_name = obj.get('model', 'unknown')
                    if isinstance(token_usage, dict):
                        model_usage_rows.append({
                            'node_execution_id': node_execution_id,
                            'model_or_service': model_name,
                            'input_tokens': token_usage.get('inputTokens', token_usage.get('prompt', 0)),
                            'output_tokens': token_usage.get('outputTokens', token_usage.get('completion', 0)),
                            'reasoning_tokens': token_usage.get('reasoningTokens', 0),
                            'cached_input_tokens': token_usage.get('cachedInputTokens', 0)
                        })
                
                # Check for tokens in nested structures
                if 'tokens' in obj:
                    tokens = obj['tokens']
                    model_name = obj.get('model', 'unknown')
                    if isinstance(tokens, dict):
                        model_usage_rows.append({
                            'node_execution_id': node_execution_id,
                            'model_or_service': model_name,
                            'input_tokens': tokens.get('prompt', 0),
                            'output_tokens': tokens.get('completion', 0),
                            'reasoning_tokens': tokens.get('reasoning', 0),
                            'cached_input_tokens': tokens.get('cachedInput', tokens.get('cached_input', 0))
                        })
                
                # Recursively search nested dictionaries
                for key, value in obj.items():
                    if isinstance(value, (dict, list)):
                        search_nested(value, path + [key])
            elif isinstance(obj, list):
                for item in obj:
                    search_nested(item, path)
        
        search_nested(data)
    
    return model_usage_rows


def debug_output_data_structure(output_data, node_execution_id):
    """
    Print the structure of output_data for debugging.
    """
    print(f"\n--- Debug: output_data structure for node_execution_id {node_execution_id} ---")
    
    if output_data is None:
        print("output_data is None")
        return
    
    # Parse JSON if it's a string
    if isinstance(output_data, str):
        try:
            data = json.loads(output_data)
        except json.JSONDecodeError:
            print(f"output_data is a string but not valid JSON. First 200 chars: {output_data[:200]}")
            return
    else:
        data = output_data
    
    # Print type and top-level keys
    print(f"Type: {type(data)}")
    if isinstance(data, dict):
        print(f"Top-level keys: {list(data.keys())[:20]}")  # First 20 keys
        # Check for common token-related keys
        token_keys = [k for k in data.keys() if 'token' in k.lower() or 'model' in k.lower() or 'usage' in k.lower()]
        if token_keys:
            print(f"Token/model/usage related keys found: {token_keys}")
    elif isinstance(data, list):
        print(f"List with {len(data)} items")
        if len(data) > 0:
            print(f"First item type: {type(data[0])}")
            if isinstance(data[0], dict):
                print(f"First item keys: {list(data[0].keys())[:20]}")
    
    # Print a sample of the data (first 500 chars)
    data_str = json.dumps(data, indent=2) if isinstance(data, (dict, list)) else str(data)
    print(f"Sample (first 500 chars):\n{data_str[:500]}")
    print("--- End Debug ---\n")


def extract_semrush_usage_from_output_data(output_data, node_execution_id):
    """
    Extract Semrush API usage information from output_data JSON.
    Semrush pricing is based on keywords, so we track:
    - Total keyword count (from keywords arrays)
    - API call count (number of different endpoints called)
    
    Args:
        output_data: JSON string or dict containing output data
        node_execution_id: The node execution ID for this row
        
    Returns:
        List of dictionaries with Semrush usage information
    """
    semrush_usage_rows = []
    
    if output_data is None:
        return semrush_usage_rows
    
    # Parse JSON if it's a string
    if isinstance(output_data, str):
        try:
            data = json.loads(output_data)
        except json.JSONDecodeError:
            return semrush_usage_rows
    else:
        data = output_data
    
    # Search for semrush data in nodeContext
    def search_semrush(obj, path=[]):
        if isinstance(obj, dict):
            # Check for semrush field
            if 'semrush' in obj:
                semrush_data = obj['semrush']
                if isinstance(semrush_data, dict):
                    # Count API calls (different endpoints)
                    api_call_count = 0
                    total_keyword_count = 0
                    
                    # Count keywords from keywords array
                    keywords_array = semrush_data.get('keywords')
                    if keywords_array and isinstance(keywords_array, list):
                        api_call_count += 1
                        total_keyword_count += len(keywords_array)
                    
                    # Count keywords from domainOrganicSearches array
                    domain_organic = semrush_data.get('domainOrganicSearches')
                    if domain_organic and isinstance(domain_organic, list):
                        api_call_count += 1
                        total_keyword_count += len(domain_organic)
                    
                    # urlOverviews and domainOverview don't have keyword arrays
                    # but they represent API calls
                    if semrush_data.get('urlOverviews'):
                        api_call_count += 1
                        # urlOverviews has organic_keywords as a string (summary), not array
                    
                    if semrush_data.get('domainOverview'):
                        api_call_count += 1
                        # domainOverview has organic_keywords as a string (summary), not array
                    
                    if api_call_count > 0:
                        # Create one row for Semrush usage with aggregated counts
                        semrush_usage_rows.append({
                            'node_execution_id': node_execution_id,
                            'model_or_service': 'SEMRUSH_API',
                            'input_tokens': 0,  # APIs don't use tokens
                            'output_tokens': 0,
                            'reasoning_tokens': 0,
                            'cached_input_tokens': 0,
                            'keyword_count': total_keyword_count,
                            'call_count': api_call_count
                        })
            
            # Recursively search nested structures
            for key, value in obj.items():
                if isinstance(value, (dict, list)):
                    search_semrush(value, path + [key])
        elif isinstance(obj, list):
            for item in obj:
                search_semrush(item, path)
    
    search_semrush(data)
    return semrush_usage_rows


def extract_api_usage_from_node_execution(row):
    """
    Extract API usage from node execution row.
    Tracks API calls based on functionName and endpoint.
    
    Args:
        row: DataFrame row with function_name, endpoint, http_method, http_status_code
        
    Returns:
        List of dictionaries with API usage information
    """
    api_usage_rows = []
    node_execution_id = row['node_execution_id']
    function_name = row.get('function_name')
    endpoint = row.get('endpoint')
    http_method = row.get('http_method')
    http_status_code = row.get('http_status_code')
    
    # Skip if no API call indicators
    if not function_name and not endpoint:
        return api_usage_rows
    
    # Determine API service from function_name or endpoint
    api_service = None
    
    # Check function_name for API indicators
    if function_name:
        func_lower = function_name.lower()
        if 'youtube' in func_lower or 'youtube' in (endpoint or '').lower():
            api_service = 'YOUTUBE_API'
        elif 'tiktok' in func_lower or 'tiktok' in (endpoint or '').lower():
            api_service = 'TIKTOK_API'
        elif 'facebook' in func_lower or 'facebook' in (endpoint or '').lower():
            api_service = 'FACEBOOK_API'
        elif 'instagram' in func_lower or 'instagram' in (endpoint or '').lower():
            api_service = 'INSTAGRAM_API'
        elif 'x' in func_lower or 'twitter' in func_lower or 'x.com' in (endpoint or '').lower() or 'twitter.com' in (endpoint or '').lower():
            api_service = 'X_API'
        elif 'threads' in func_lower or 'threads' in (endpoint or '').lower():
            api_service = 'THREADS_API'
        elif 'google' in func_lower or 'googleapis.com' in (endpoint or '').lower():
            if 'ads' in func_lower or 'adwords' in func_lower:
                api_service = 'GOOGLE_ADS_API'
            elif 'analytics' in func_lower:
                api_service = 'GOOGLE_ANALYTICS_API'
            elif 'search' in func_lower or 'searchconsole' in func_lower:
                api_service = 'GOOGLE_SEARCH_CONSOLE_API'
            else:
                api_service = 'GOOGLE_API'
        elif 'semrush' in func_lower or 'semrush' in (endpoint or '').lower():
            # Semrush is handled separately, skip here
            return api_usage_rows
        elif endpoint:
            # Generic API call
            api_service = 'GENERIC_API'
    
    if api_service:
        api_usage_rows.append({
            'node_execution_id': node_execution_id,
            'model_or_service': api_service,
            'input_tokens': 0,
            'output_tokens': 0,
            'reasoning_tokens': 0,
            'cached_input_tokens': 0,
            'keyword_count': None,
            'call_count': 1  # One API call
        })
    
    return api_usage_rows


def get_model_pricing(model_name):
    """
    Get pricing for a model based on its name.
    Returns a tuple of (input_price, output_price, cached_input_price) per million tokens.
    Returns None if model is not found or is an API service.
    
    Args:
        model_name: Name of the model or service
        
    Returns:
        Tuple of (input_price, output_price, cached_input_price) or None
    """
    if not model_name:
        return None
    
    model_upper = model_name.upper()
    
    # Skip API services (they don't have token pricing)
    if '_API' in model_upper or model_upper == 'SEMRUSH_API':
        return None
    
    # Map model names to pricing constants
    pricing_map = {
        'GROK_4_FAST_NON_REASONING': (GROK_4_FAST_NON_REASONING_PRICING_INPUT, GROK_4_FAST_NON_REASONING_PRICING_OUTPUT, None),
        'GROK_4_FAST_REASONING': (GROK_4_FAST_REASONING_PRICING_INPUT, GROK_4_FAST_REASONING_PRICING_OUTPUT, None),
        'GEMINI_2_5_FLASH_LITE': (GEMINI_2_5_FLASH_LITE_PRICING_INPUT, GEMINI_2_5_FLASH_LITE_PRICING_OUTPUT, GEMINI_2_5_FLASH_LITE_PRICING_INPUT_CACHED),
        'GEMINI_2_5_FLASH': (GEMINI_2_5_FLASH_PRICING_INPUT, GEMINI_2_5_FLASH_PRICING_OUTPUT, GEMINI_2_5_FLASH_PRICING_INPUT_CACHED),
        'GEMINI_2_5_PRO': (GEMINI_2_5_PRO_PRICING_INPUT, GEMINI_2_5_PRO_PRICING_OUTPUT, GEMINI_2_5_PRO_PRICING_INPUT_CACHED),
        'GEMINI_3_PRO': (GEMINI_3_PRO_PRICING_INPUT, GEMINI_3_PRO_PRICING_OUTPUT, GEMINI_3_PRO_PRICING_INPUT_CACHED),
        'GEMINI_2_5_FLASH_IMAGE': (GEMINI_2_5_FLASH_IMAGE_INPUT, GEMINI_2_5_FLASH_OUTPUT_TEXT, None),  # Note: Image output uses different pricing
    }
    
    # Try exact match first
    if model_upper in pricing_map:
        return pricing_map[model_upper]
    
    # Try partial matches for variations
    for key, pricing in pricing_map.items():
        if key in model_upper:
            return pricing
    
    # Default: no pricing found
    return None


def calculate_token_costs(row):
    """
    Calculate costs for a row based on token usage and model pricing.
    Adds input_cost, output_cost, cached_input_cost, and total_cost columns.
    
    Args:
        row: DataFrame row with model_or_service, input_tokens, output_tokens, 
             reasoning_tokens, cached_input_tokens
        
    Returns:
        Dictionary with cost columns
    """
    model_name = row.get('model_or_service', '')
    input_tokens = row.get('input_tokens', 0) or 0
    output_tokens = row.get('output_tokens', 0) or 0
    reasoning_tokens = row.get('reasoning_tokens', 0) or 0
    cached_input_tokens = row.get('cached_input_tokens', 0) or 0
    
    # Get pricing for the model
    pricing = get_model_pricing(model_name)
    
    if pricing is None:
        # No pricing available (API services, unknown models)
        return {
            'input_cost': None,
            'output_cost': None,
            'cached_input_cost': None,
            'total_cost': None
        }
    
    input_price, output_price, cached_input_price = pricing
    
    # Calculate costs (pricing is per million tokens)
    input_cost = (input_tokens / 1_000_000) * input_price if input_price and input_tokens > 0 else None
    output_cost = (output_tokens / 1_000_000) * output_price if output_price and output_tokens > 0 else None
    cached_input_cost = (cached_input_tokens / 1_000_000) * cached_input_price if cached_input_price and cached_input_tokens > 0 else None
    
    # For reasoning tokens, use output pricing (as per GROK models)
    # Reasoning tokens are typically charged at output price
    reasoning_cost = (reasoning_tokens / 1_000_000) * output_price if reasoning_tokens > 0 and output_price else None
    
    # Calculate total cost
    total_cost = 0.0
    if input_cost is not None:
        total_cost += input_cost
    if output_cost is not None:
        total_cost += output_cost
    if cached_input_cost is not None:
        total_cost += cached_input_cost
    if reasoning_cost is not None:
        total_cost += reasoning_cost
    
    # Return None for total_cost if all components are None
    if total_cost == 0.0 and all(x is None for x in [input_cost, output_cost, cached_input_cost, reasoning_cost]):
        total_cost = None
    
    return {
        'input_cost': input_cost,
        'output_cost': output_cost,
        'cached_input_cost': cached_input_cost,
        'total_cost': total_cost
    }


def create_condensed_token_usage_df(df, debug=False):
    """
    Create a condensed DataFrame with model usage information.
    Each row represents one model usage for one node_execution_id.
    
    Args:
        df: DataFrame with node_execution_id, output_data, completed_at columns
        debug: If True, print debug information about output_data structure
        
    Returns:
        DataFrame with columns: node_execution_id, model, input_tokens, output_tokens, reasoning_tokens, cached_input_tokens, input_cost, output_cost, cached_input_cost, total_cost
    """
    all_model_usage = []
    all_services = []
    all_api_calls = []
    models_found = set()
    services_found = set()
    apis_found = set()
    
    for _, row in df.iterrows():
        node_execution_id = row['node_execution_id']
        output_data = row['output_data']
        
        if debug:
            debug_output_data_structure(output_data, node_execution_id)
        
        # Extract model usage (LLM tokens)
        model_usage_rows = extract_model_usage_from_output_data(output_data, node_execution_id)
        all_model_usage.extend(model_usage_rows)
        
        # Track unique models found
        for model_row in model_usage_rows:
            models_found.add(model_row.get('model_or_service', 'unknown'))
        
        # Extract Semrush API usage (non-token services)
        semrush_usage_rows = extract_semrush_usage_from_output_data(output_data, node_execution_id)
        all_services.extend(semrush_usage_rows)
        
        # Track unique services found
        for service_row in semrush_usage_rows:
            if service_row.get('model_or_service') and 'SEMRUSH' in service_row.get('model_or_service', ''):
                services_found.add('SEMRUSH')
        
        # Extract API calls from node execution metadata
        api_usage_rows = extract_api_usage_from_node_execution(row)
        all_api_calls.extend(api_usage_rows)
        
        # Track unique APIs found
        for api_row in api_usage_rows:
            apis_found.add(api_row.get('model_or_service', 'unknown'))
    
    # Print summary of what was found
    if models_found:
        print(f"\nModels found: {sorted(models_found)}")
        # Check for non-Gemini models
        non_gemini = [m for m in models_found if 'GEMINI' not in m.upper()]
        if non_gemini:
            print(f"Non-Gemini models: {sorted(non_gemini)}")
    
    if services_found:
        print(f"API Services found: {sorted(services_found)}")
    
    if apis_found:
        print(f"External APIs found: {sorted(apis_found)}")
    
    if not all_model_usage and not all_services and not all_api_calls:
        print("Warning: No model or service usage data found in output_data")
        return pd.DataFrame(columns=['node_execution_id', 'model_or_service', 'input_tokens', 'output_tokens', 'reasoning_tokens', 'cached_input_tokens', 'input_cost', 'output_cost', 'cached_input_cost', 'total_cost', 'keyword_count', 'call_count'])
    
    # Combine model usage, service usage, and API calls
    all_usage = all_model_usage + all_services + all_api_calls
    
    # Create DataFrame - each row is already one model/service usage instance
    condensed_df = pd.DataFrame(all_usage)
    
    # Ensure we have the right columns
    if len(condensed_df) > 0:
        # Make sure 'model_or_service' column exists (it should from our extraction functions)
        if 'model_or_service' not in condensed_df.columns:
            condensed_df['model_or_service'] = 'unknown'
        
        # Add cached_input_tokens column if it doesn't exist (for rows that don't have it)
        if 'cached_input_tokens' not in condensed_df.columns:
            condensed_df['cached_input_tokens'] = 0
        
        # Add keyword_count and call_count columns if they don't exist (for non-Semrush rows)
        if 'keyword_count' not in condensed_df.columns:
            condensed_df['keyword_count'] = None
        if 'call_count' not in condensed_df.columns:
            condensed_df['call_count'] = None
        
        # Convert to nullable integer type (Int64) to allow NULL values for non-Semrush entries
        # Non-Semrush rows will have None/NULL, Semrush rows will have actual counts
        condensed_df['keyword_count'] = condensed_df['keyword_count'].astype('Int64')
        condensed_df['call_count'] = condensed_df['call_count'].astype('Int64')
        
        # Calculate costs for each row
        cost_data = condensed_df.apply(calculate_token_costs, axis=1)
        cost_df = pd.DataFrame(list(cost_data))
        
        # Add cost columns to the DataFrame
        condensed_df['input_cost'] = cost_df['input_cost']
        condensed_df['output_cost'] = cost_df['output_cost']
        condensed_df['cached_input_cost'] = cost_df['cached_input_cost']
        condensed_df['total_cost'] = cost_df['total_cost']
        
        condensed_df = condensed_df[['node_execution_id', 'model_or_service', 'input_tokens', 'output_tokens', 'reasoning_tokens', 'cached_input_tokens', 'input_cost', 'output_cost', 'cached_input_cost', 'total_cost', 'keyword_count', 'call_count']]
    
    return condensed_df


def save_to_database(df, table_name='workflow_node_executions_condensed_token_usage'):
    """
    Save the condensed token usage DataFrame to a database table.
    Creates the table if it doesn't exist.
    
    Args:
        df: DataFrame with token usage data
        table_name: Name of the table to save to
    """
    if df.empty:
        print("No data to save to database.")
        return
    
    engine = get_db_connection()
    
    try:
        # Create table if it doesn't exist
        # Use proper identifier quoting for table name
        from sqlalchemy import inspect
        inspector = inspect(engine)
        existing_tables = inspector.get_table_names()
        
        if table_name not in existing_tables:
            create_table_query = text(f"""
                CREATE TABLE "{table_name}" (
                    id SERIAL PRIMARY KEY,
                    node_execution_id VARCHAR(255) NOT NULL,
                    model_or_service VARCHAR(255) NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
                    input_cost NUMERIC(10, 6) DEFAULT NULL,
                    output_cost NUMERIC(10, 6) DEFAULT NULL,
                    cached_input_cost NUMERIC(10, 6) DEFAULT NULL,
                    total_cost NUMERIC(10, 6) DEFAULT NULL,
                    keyword_count INTEGER DEFAULT NULL,
                    call_count INTEGER DEFAULT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            with engine.connect() as conn:
                conn.execute(create_table_query)
                conn.commit()
            print(f"Created table {table_name}.")
        else:
            print(f"Table {table_name} already exists.")
            # Check if cached_input_tokens, cost columns, keyword_count and call_count columns exist, add them if not
            try:
                with engine.connect() as conn:
                    # Check if columns exist
                    check_columns_query = text(f"""
                        SELECT column_name 
                        FROM information_schema.columns 
                        WHERE table_name = '{table_name}' 
                        AND column_name IN ('cached_input_tokens', 'input_cost', 'output_cost', 'cached_input_cost', 'total_cost', 'keyword_count', 'call_count')
                    """)
                    existing_columns = pd.read_sql(check_columns_query, conn)
                    existing_column_names = existing_columns['column_name'].tolist()
                    
                    if 'cached_input_tokens' not in existing_column_names:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN cached_input_tokens INTEGER NOT NULL DEFAULT 0'))
                        print("Added cached_input_tokens column.")
                    
                    if 'input_cost' not in existing_column_names:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN input_cost NUMERIC(10, 6) DEFAULT NULL'))
                        print("Added input_cost column.")
                    
                    if 'output_cost' not in existing_column_names:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN output_cost NUMERIC(10, 6) DEFAULT NULL'))
                        print("Added output_cost column.")
                    
                    if 'cached_input_cost' not in existing_column_names:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN cached_input_cost NUMERIC(10, 6) DEFAULT NULL'))
                        print("Added cached_input_cost column.")
                    
                    if 'total_cost' not in existing_column_names:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN total_cost NUMERIC(10, 6) DEFAULT NULL'))
                        print("Added total_cost column.")
                    
                    if 'keyword_count' not in existing_column_names:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN keyword_count INTEGER DEFAULT NULL'))
                        print("Added keyword_count column.")
                    
                    if 'call_count' not in existing_column_names:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN call_count INTEGER DEFAULT NULL'))
                        print("Added call_count column.")
                    
                    conn.commit()
            except Exception as e:
                print(f"Note: Could not add columns (they may already exist): {e}")
        
        # Clear existing data (optional - remove if you want to append instead)
        # Uncomment the next 3 lines if you want to replace data each time
        # with engine.connect() as conn:
        #     conn.execute(text(f"TRUNCATE TABLE {table_name}"))
        #     conn.commit()
        
        # Replace entire table with new data
        print(f"Replacing entire table with {len(df)} rows in {table_name}...")
        df.to_sql(
            table_name,
            engine,
            if_exists='replace',  # Replace entire table each time
            index=False,
            method='multi'  # Faster insertion
        )
        
        print(f"Successfully replaced {table_name} table with {len(df)} rows.")
        
    except Exception as e:
        print(f"Error saving to database: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        engine.dispose()


def main():
    """Main function to fetch data and create condensed token usage report."""
    try:
        print("Connecting to PostgreSQL database...")
        
        # Set limit to None to process all rows, or specify a number to limit
        limit = None  # Change to a number (e.g., 2) to limit rows for testing
        df = get_workflow_node_executions(limit=limit)
        
        print(f"\nSuccessfully fetched {len(df)} rows from workflow_node_executions table.")
        
        # Create condensed token usage DataFrame
        print("\nExtracting model usage from output_data...")
        condensed_df = create_condensed_token_usage_df(df, debug=False)
        
        print(f"\nCreated condensed token usage DataFrame with {len(condensed_df)} rows.")
        print("\nFirst few rows of condensed token usage data:")
        print(condensed_df.head(10).to_string())
        
        # Save to database
        save_to_database(condensed_df)
        
        # Also save to CSV for backup/reference
        output_file = 'condensed_token_usage.csv'
        condensed_df.to_csv(output_file, index=False)
        print(f"\nData also saved to {output_file} for reference")
        
        return condensed_df
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()

