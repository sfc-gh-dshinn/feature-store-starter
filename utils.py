"""
Library for analyzing data lineage from Snowflake Feature Store.

This module provides functions to analyze feature lineage and extract DDL definitions
for datasets created from feature views.
"""

import os
from typing import Dict, List, Optional
from snowflake.snowpark import Session
from snowflake.ml.feature_store import FeatureStore
import pandas as pd
import sqlglot
from sqlglot import parse_one


def list_feature_stores(session: Session, database: str) -> pd.DataFrame:
    """
    List all feature stores (schemas with Feature Store objects) in a database.
    
    Args:
        session: Snowflake session
        database: Database name
        
    Returns:
        Pandas DataFrame with columns:
        - schema_name: Name of the feature store (schema)
        - dynamic_table_count: Number of managed feature views (dynamic tables)
        - view_count: Number of external feature views (views)
        - total_feature_views: Total feature views (dynamic tables + views)
        - entity_count: Number of entities (entity tags)
    """
    query = f"""
    WITH dynamic_tables AS (
        SELECT 
            table_schema as schema_name,
            COUNT(*) as dt_count
        FROM {database}.INFORMATION_SCHEMA.TABLES
        WHERE table_type = 'DYNAMIC TABLE'
        GROUP BY table_schema
    ),
    views AS (
        SELECT 
            table_schema as schema_name,
            COUNT(*) as view_count
        FROM {database}.INFORMATION_SCHEMA.VIEWS
        GROUP BY table_schema
    ),
    feature_store_tags AS (
        SELECT DISTINCT
            tag_schema as schema_name
        FROM {database}.INFORMATION_SCHEMA.TAGS
        WHERE tag_name = 'SNOWML_FEATURE_STORE_OBJECT'
    ),
    entity_tags AS (
        SELECT 
            tag_schema as schema_name,
            COUNT(*) as entity_count
        FROM {database}.INFORMATION_SCHEMA.TAGS
        WHERE tag_name LIKE 'SNOWML_FEATURE_STORE_ENTITY_%'
        GROUP BY tag_schema
    )
    SELECT 
        t.schema_name,
        COALESCE(dt.dt_count, 0) as dynamic_table_count,
        COALESCE(v.view_count, 0) as view_count,
        COALESCE(dt.dt_count, 0) + COALESCE(v.view_count, 0) as total_feature_views,
        COALESCE(e.entity_count, 0) as entity_count
    FROM feature_store_tags t
    LEFT JOIN dynamic_tables dt ON t.schema_name = dt.schema_name
    LEFT JOIN views v ON t.schema_name = v.schema_name
    LEFT JOIN entity_tags e ON t.schema_name = e.schema_name
    ORDER BY total_feature_views DESC, entity_count DESC, t.schema_name
    """
    
    try:
        result = session.sql(query).to_pandas()
        return result
    except Exception as e:
        # Fallback: try listing all schemas and checking each one
        schemas_df = session.sql(f"SHOW SCHEMAS IN DATABASE {database}").to_pandas()
        feature_stores = []
        
        for _, row in schemas_df.iterrows():
            schema_name = row['name']
            try:
                # Try to check if schema has feature store tag
                tag_query = f"""
                SELECT COUNT(*) as cnt 
                FROM {database}.INFORMATION_SCHEMA.TAGS 
                WHERE tag_schema = '{schema_name}' 
                AND tag_name = 'SNOWML_FEATURE_STORE_OBJECT'
                """
                tag_result = session.sql(tag_query).collect()
                if tag_result and tag_result[0]['CNT'] > 0:
                    feature_stores.append({
                        'schema_name': schema_name,
                        'dynamic_table_count': 0,
                        'view_count': 0,
                        'total_feature_views': 0,
                        'entity_count': 0
                    })
            except:
                continue
        
        return pd.DataFrame(feature_stores)


def get_feature_store(
    session: Session,
    database: str,
    feature_store_name: str,
    default_warehouse: Optional[str] = None
) -> FeatureStore:
    """
    Get/connect to a Feature Store.
    
    Args:
        session: Snowflake session
        database: Database name
        feature_store_name: Feature Store name (schema name in Snowflake)
        default_warehouse: Optional warehouse name. If None, uses session's current warehouse.
        
    Returns:
        FeatureStore instance
    """
    if default_warehouse is None:
        default_warehouse = session.get_current_warehouse()
    
    return FeatureStore(
        session=session,
        database=database,
        name=feature_store_name,
        default_warehouse=default_warehouse
    )


def get_feature_view_ddl(
    session: Session,
    database: str,
    feature_store_name: str,
    feature_view_name: str,
    version: str
) -> str:
    """
    Get the DDL for a specific feature view.
    
    Args:
        session: Snowflake session
        database: Database name
        feature_store_name: Feature Store name (schema name in Snowflake)
        feature_view_name: Name of the feature view
        version: Version of the feature view
        
    Returns:
        DDL string for the feature view
        
    Raises:
        Exception: If the feature view doesn't exist or DDL cannot be retrieved
    """
    table_name = f'"{feature_view_name}${version}"'
    
    # Try DYNAMIC_TABLE first (for managed feature views)
    try:
        ddl_query = f"SELECT GET_DDL('DYNAMIC_TABLE', '{database}.{feature_store_name}.{table_name}')"
        ddl_result = session.sql(ddl_query).collect()
        if ddl_result:
            return ddl_result[0][0]
    except Exception as e:
        # If not a dynamic table, try VIEW (for external feature views)
        try:
            ddl_query = f"SELECT GET_DDL('VIEW', '{database}.{feature_store_name}.{table_name}')"
            ddl_result = session.sql(ddl_query).collect()
            if ddl_result:
                return ddl_result[0][0]
        except Exception as e2:
            raise Exception(
                f"Could not retrieve DDL for feature view {feature_view_name} v{version}. "
                f"Dynamic table error: {e}. View error: {e2}"
            )
    
    raise Exception(f"No DDL found for feature view {feature_view_name} v{version}")


def _extract_feature_description(ddl: str, col_name: str) -> str:
    """
    Extract the feature description from the COMMENT in CREATE statement.
    """
    import re
    comment_pattern = rf'\b{col_name}\b\s+COMMENT\s+\'([^\']+)\''
    match = re.search(comment_pattern, ddl, re.IGNORECASE)
    if match:
        return match.group(1)
    return ""


def _extract_column_from_ddl(ddl: str, col_name: str, expand_ctes: bool = True) -> str:
    """
    Extract the definition for a specific column from DDL using sqlglot.
    Returns the SQL expression from the SELECT clause, with optional CTE expansion.
    """
    col_name_upper = col_name.upper()
    
    try:
        # Parse DDL with sqlglot
        parsed = parse_one(ddl, dialect='snowflake')
        
        # Get the main SELECT statement (parsed.expression)
        main_select = parsed.expression
        
        # Build CTE lookup map if we need to expand
        cte_map = {}
        alias_to_cte = {}  # Maps table aliases (like 'pd') to CTE names (like 'product_diversity')
        
        if expand_ctes and hasattr(main_select, 'ctes') and main_select.ctes:
            # Build CTE name -> columns mapping
            for cte in main_select.ctes:
                cte_name = cte.alias.lower()  # Use lowercase for consistency
                cte_select = cte.this
                # Map column names to their expressions in this CTE
                cte_columns = {}
                if hasattr(cte_select, 'expressions'):
                    for expr in cte_select.expressions:
                        cte_col_name = expr.alias_or_name.upper()
                        cte_columns[cte_col_name] = expr
                cte_map[cte_name] = {'select': cte_select, 'columns': cte_columns}
            
            # Build alias -> CTE mapping from FROM/JOIN clauses
            from sqlglot import exp
            for table_node in main_select.find_all(exp.Table):
                table_name = table_node.name.lower()
                table_alias = table_node.alias_or_name.lower()
                # If this table references a CTE, map the alias to the CTE name
                if table_name in cte_map:
                    alias_to_cte[table_alias] = table_name
        
        # Find the column expression by alias
        for expr in main_select.expressions:
            if expr.alias_or_name.upper() == col_name_upper:
                if expand_ctes and cte_map:
                    # Expand CTE references
                    return _expand_cte_references(expr, cte_map, alias_to_cte)
                else:
                    # Return the SQL representation
                    return expr.sql(dialect='snowflake')
        
        # Column not found in SELECT, try to get COMMENT from CREATE
        import re
        comment_pattern = rf'\b{col_name}\b\s+COMMENT\s+\'([^\']+)\''
        comment_match = re.search(comment_pattern, ddl, re.IGNORECASE)
        if comment_match:
            comment = comment_match.group(1)
            return f"{col_name}\n{comment}"
            
    except Exception as e:
        # Fallback: try COMMENT extraction
        import re
        comment_pattern = rf'\b{col_name}\b\s+COMMENT\s+\'([^\']+)\''
        comment_match = re.search(comment_pattern, ddl, re.IGNORECASE)
        if comment_match:
            comment = comment_match.group(1)
            return f"{col_name}\n{comment}"
    
    return f"{col_name} (not found in DDL)"


def _expand_cte_references(expr, cte_map: dict, alias_to_cte: dict, depth: int = 0, max_depth: int = 3) -> str:
    """
    Recursively expand CTE references in an expression.
    
    alias_to_cte maps table aliases (like 'pd') to CTE names (like 'product_diversity')
    """
    from sqlglot import exp
    
    # Prevent infinite recursion
    if depth > max_depth:
        return expr.sql(dialect='snowflake')
    
    # Check if this is a simple column reference like "pd.UNIQUE_PRODUCTS_LIFETIME"
    if isinstance(expr, exp.Column):
        table_alias = expr.table.lower() if expr.table else None
        col_name = expr.name.upper()
        
        # Resolve table alias to CTE name
        cte_name = alias_to_cte.get(table_alias, table_alias)
        
        # Look up in CTE map
        if cte_name and cte_name in cte_map:
            cte_info = cte_map[cte_name]
            if col_name in cte_info['columns']:
                # Found it! Recursively expand
                cte_expr = cte_info['columns'][col_name]
                return _expand_cte_references(cte_expr, cte_map, alias_to_cte, depth + 1, max_depth)
    
    # Check if this is an aliased expression (e.g., "pd.COL AS NEW_NAME")
    if isinstance(expr, exp.Alias):
        # Expand the inner expression
        inner_expanded = _expand_cte_references(expr.this, cte_map, alias_to_cte, depth, max_depth)
        # Return with the alias
        alias_name = expr.alias
        return f"{inner_expanded} AS {alias_name}"
    
    # For complex expressions, walk the tree and replace CTE references
    sql_str = expr.sql(dialect='snowflake')
    
    # Find and replace CTE column references
    for node in expr.walk():
        if isinstance(node, exp.Column):
            table_alias = node.table.lower() if node.table else None
            col_name = node.name.upper()
            
            # Resolve table alias to CTE name
            cte_name = alias_to_cte.get(table_alias, table_alias)
            
            if cte_name and cte_name in cte_map:
                cte_info = cte_map[cte_name]
                if col_name in cte_info['columns']:
                    cte_expr = cte_info['columns'][col_name]
                    expanded_str = _expand_cte_references(cte_expr, cte_map, alias_to_cte, depth + 1, max_depth)
                    # Replace in SQL string
                    original_ref = node.sql(dialect='snowflake')
                    # Remove AS alias if present in expanded string
                    if ' AS ' in expanded_str.upper():
                        expanded_str = expanded_str.split(' AS ')[0].strip()
                    sql_str = sql_str.replace(original_ref, f"({expanded_str})")
    
    return sql_str


def _get_feature_view_info(
    session: Session,
    fs: FeatureStore,
    feature_views_df: List,
    database: str,
    feature_store_name: str,
    verbose: bool = True
) -> Dict[str, Dict]:
    """
    Load feature view metadata including DDL definitions.
    
    Args:
        session: Snowflake session
        fs: FeatureStore instance
        feature_views_df: List of feature view rows from fs.list_feature_views()
        database: Database name
        feature_store_name: Feature Store name (schema)
        verbose: Print progress messages
        
    Returns:
        Dictionary mapping feature view names to their metadata
    """
    feature_view_info = {}
    
    for fv_row in feature_views_df:
        fv_name = fv_row['NAME']
        fv_version = fv_row['VERSION']
        
        if verbose:
            print(f"  Processing {fv_name} v{fv_version}...")
        
        try:
            # First, try to get DDL directly (this works even if source tables don't exist)
            table_name = f'"{fv_name}${fv_version}"'
            ddl_query = f"SELECT GET_DDL('DYNAMIC_TABLE', '{database}.{feature_store_name}.{table_name}')"
            ddl_result = session.sql(ddl_query).collect()
            
            if not ddl_result:
                if verbose:
                    print(f"    Warning: No DDL found for {fv_name}")
                continue
                
            ddl = ddl_result[0][0]
            
            # Extract entities and description from the list_feature_views result
            entities_str = fv_row['ENTITIES'] if 'ENTITIES' in fv_row else '[]'
            entities = eval(entities_str) if entities_str and entities_str != '[]' else []
            entity_names = entities if isinstance(entities, list) else [entities]
            
            description = fv_row['DESC'] if 'DESC' in fv_row else 'No description'
            
            # Parse columns from DDL using sqlglot
            try:
                from sqlglot import parse_one
                parsed = parse_one(ddl, dialect='snowflake')
                
                # Get the main SELECT statement
                main_select = parsed.expression
                
                # Extract column names from SELECT expressions
                fv_columns = []
                if hasattr(main_select, 'expressions'):
                    for expr in main_select.expressions:
                        col_name = expr.alias_or_name.upper()
                        fv_columns.append(col_name)
                
                if not fv_columns:
                    # Fallback: try to extract from CREATE columns if no SELECT
                    if hasattr(parsed, 'this') and hasattr(parsed.this, 'expressions'):
                        for col_def in parsed.this.expressions:
                            if hasattr(col_def, 'name'):
                                fv_columns.append(col_def.name.upper())
            except Exception as parse_error:
                if verbose:
                    print(f"    Warning: Could not parse DDL with sqlglot: {parse_error}")
                fv_columns = []
            
            feature_view_info[fv_name] = {
                'version': fv_version,
                'description': description,
                'columns': set(fv_columns),
                'entity': ", ".join(entity_names) if entity_names else "None",
                'ddl': ddl,
                'all_columns': fv_columns
            }
            
            if verbose:
                print(f"    ✓ Loaded {len(fv_columns)} columns")
                
        except Exception as e:
            if verbose:
                print(f"    Warning: Could not load {fv_name}: {e}")
    
    return feature_view_info


def _get_dataset_metadata(
    session: Session,
    database: str,
    feature_store_name: str,
    dataset_name: str,
    dataset_version: str
) -> dict:
    """
    Get the full metadata for a dataset version.
    
    Args:
        session: Snowflake session
        database: Database name
        feature_store_name: Feature Store name (schema name in Snowflake)
        dataset_name: Name of the dataset
        dataset_version: Version of the dataset
        
    Returns:
        Dictionary containing the parsed metadata properties
    """
    import json
    from snowflake.ml.dataset import load_dataset
    
    # Load the dataset
    dataset_full_name = f"{database}.{feature_store_name}.{dataset_name}"
    ds = load_dataset(session, dataset_full_name, dataset_version)
    
    # Get version metadata using internal method
    versions = ds._list_versions()
    
    # Find the matching version
    for version_row in versions:
        if version_row['version'] == dataset_version:
            # Parse metadata JSON
            metadata_str = version_row['metadata']
            metadata = json.loads(metadata_str)
            return metadata.get('properties', {})
    
    return {}


def get_dataset_label_columns(
    session: Session,
    database: str,
    feature_store_name: str,
    dataset_name: str,
    dataset_version: str
) -> List[str]:
    """
    Get the label columns from a dataset's metadata.
    
    Args:
        session: Snowflake session
        database: Database name
        feature_store_name: Feature Store name (schema name in Snowflake)
        dataset_name: Name of the dataset
        dataset_version: Version of the dataset
        
    Returns:
        List of label column names
    """
    try:
        properties = _get_dataset_metadata(
            session, database, feature_store_name, dataset_name, dataset_version
        )
        
        # Extract spine_label_cols from properties
        # The key in metadata is 'spine_label_cols'
        label_cols = properties.get('spine_label_cols', [])
        
        # Handle case where it might be stored as a JSON string
        if isinstance(label_cols, str):
            import json
            label_cols = json.loads(label_cols)
        
        return label_cols if label_cols else []
    
    except Exception as e:
        print(f"Could not retrieve label columns from metadata: {e}")
        return []


def get_dataset_feature_view_lineage(
    session: Session,
    database: str,
    feature_store_name: str,
    dataset_name: str,
    dataset_version: str
) -> pd.DataFrame:
    """
    Get the feature views used to create a dataset from its metadata.
    
    This is much faster than using ds.lineage() as it reads directly from
    the dataset's stored metadata without traversing the lineage graph.
    
    Args:
        session: Snowflake session
        database: Database name
        feature_store_name: Feature Store name (schema name in Snowflake)
        dataset_name: Name of the dataset
        dataset_version: Version of the dataset
        
    Returns:
        Pandas DataFrame with columns: database, schema, feature_view_name, feature_view_version
    """
    import json
    
    try:
        properties = _get_dataset_metadata(
            session, database, feature_store_name, dataset_name, dataset_version
        )
        
        # Extract compact_feature_views from properties
        compact_fvs = properties.get('compact_feature_views', [])
        
        if not compact_fvs:
            return pd.DataFrame(columns=['database', 'schema', 'feature_view_name', 'feature_view_version'])
        
        # Parse each feature view JSON
        feature_views = []
        for fv_json_str in compact_fvs:
            fv_info = json.loads(fv_json_str)
            feature_views.append({
                'database': fv_info.get('db'),
                'schema': fv_info.get('sch'),
                'feature_view_name': fv_info.get('name'),
                'feature_view_version': fv_info.get('version')
            })
        
        return pd.DataFrame(feature_views)
    
    except Exception as e:
        print(f"Could not retrieve feature view metadata: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame(columns=['database', 'schema', 'feature_view_name', 'feature_view_version'])


def analyze_data_lineage(
    session: Session,
    database: str,
    feature_store_name: str,
    dataset_name: str,
    dataset_version: Optional[str] = None,
    spine_entity_cols: Optional[List[str]] = None,
    label_cols: Optional[List[str]] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Analyze lineage for a training dataset.
    
    Args:
        session: Snowflake session
        database: Database name
        feature_store_name: Feature Store name (schema name in Snowflake)
        dataset_name: Name of the dataset or table
        dataset_version: Optional version of the dataset (only for datasets created with generate_dataset)
        spine_entity_cols: Optional list of entity column names (required if not a dataset)
        label_cols: Optional list of target label column names (overrides metadata if provided)
        verbose: Print progress messages
        
    Returns:
        DataFrame with lineage information containing columns:
        - column_name: Name of the column
        - is_label: Boolean indicating if this column is a label (from spine_label_cols)
        - feature_description: Individual feature description from COMMENT
        - feature_view_name: Name of the source feature view
        - feature_view_description: Overall feature view description
        - feature_view_version: Version of the feature view
        - feature_entity: Entity name
        - ddl_definition: Full SQL definition with CTE expansion
        
    Note:
        Label columns are automatically extracted from dataset metadata (spine_label_cols).
        You can override this by explicitly providing the label_cols parameter.
    """
    if verbose:
        print(f"Connecting to feature store...")
    
    # Connect to feature store
    fs = FeatureStore(
        session=session,
        database=database,
        name=feature_store_name,
        default_warehouse=session.get_current_warehouse()
    )
    
    # Try to get dataset metadata if version is specified
    table_df = None
    label_set = set()
    spine_entity_set = set()
    
    if dataset_version:
        if verbose:
            print(f"\nRetrieving dataset metadata...")
        
        try:
            # Use the Dataset API to load the dataset
            from snowflake.ml.dataset import load_dataset
            
            dataset_full_name = f"{database}.{feature_store_name}.{dataset_name}"
            ds = load_dataset(session, dataset_full_name, dataset_version)
            
            # Get the dataframe from the dataset
            table_df = ds.read.to_snowpark_dataframe()
            
            # Extract label_cols from dataset metadata
            label_cols_from_metadata = get_dataset_label_columns(
                session, database, feature_store_name, dataset_name, dataset_version
            )
            
            if label_cols_from_metadata:
                label_set = set(label_cols_from_metadata)
                if verbose:
                    print(f"Dataset: {dataset_name} v{dataset_version}")
                    print(f"Label columns from metadata: {list(label_set)}")
            elif verbose:
                print(f"Dataset: {dataset_name} v{dataset_version}")
                print(f"No label columns found in metadata")
                
        except Exception as e:
            if verbose:
                print(f"Could not load dataset via Dataset API: {e}")
                print(f"Falling back to SHOW DATASETS query...")
            
            # Fallback to old method using SHOW DATASETS
            datasets_query = f"SHOW DATASETS LIKE '{dataset_name}' IN SCHEMA {database}.{feature_store_name}"
            try:
                datasets_df = session.sql(datasets_query).collect()
                
                if datasets_df:
                    dataset_row = datasets_df[0]
                    versions_str = dataset_row['versions']
                    
                    if versions_str and versions_str != '[]':
                        # Parse versions - they might be strings or dicts
                        versions = eval(versions_str) if isinstance(versions_str, str) else versions_str
                        
                        # Find matching version
                        version_info = None
                        for v in versions:
                            v_version = v if isinstance(v, str) else v.get('version')
                            if v_version == dataset_version:
                                version_info = v if isinstance(v, dict) else {'version': v}
                                break
                        
                        if version_info:
                            # Extract metadata from dataset
                            label_cols_from_ds = version_info.get('label_cols', [])
                            label_set = set(label_cols_from_ds) if label_cols_from_ds else set()
                            table_name = version_info.get('location')
                            
                            if verbose:
                                print(f"Dataset: {dataset_name} v{dataset_version}")
                                print(f"Label columns from dataset: {list(label_set)}")
                                if table_name:
                                    print(f"Table location: {table_name}")
            except Exception as e2:
                if verbose:
                    print(f"Could not retrieve dataset metadata: {e2}")
                    print(f"Falling back to direct table analysis...")
    
    # If no dataset metadata found, use provided parameters
    if not label_set and label_cols:
        label_set = set(label_cols)
    if not spine_entity_set and spine_entity_cols:
        spine_entity_set = set(spine_entity_cols)
    
    # Get table schema
    if verbose:
        print(f"\nAnalyzing table schema...")
    
    # If we already have table_df from Dataset API, use it
    if table_df is None:
        # Fall back to table name
        table_name = dataset_name
        full_table_name = f"{database}.{feature_store_name}.{table_name}"
        table_df = session.table(full_table_name)
    
    table_columns = [field.name for field in table_df.schema.fields]
    
    # Auto-detect spine entity columns (columns with l_0000_ prefix)
    auto_spine_cols = set([col for col in table_columns if col.startswith('l_0000_')])
    spine_entity_set = spine_entity_set.union(auto_spine_cols)
    
    if verbose:
        print(f"Found {len(table_columns)} columns")
    
    # Get feature view versions used in the dataset (if version is specified)
    dataset_feature_views = {}
    if dataset_version:
        if verbose:
            print(f"\nRetrieving feature view lineage from dataset metadata...")
        
        try:
            fv_lineage_df = get_dataset_feature_view_lineage(
                session, database, feature_store_name, dataset_name, dataset_version
            )
            
            if not fv_lineage_df.empty:
                # Build a map of feature_view_name -> version from the dataset metadata
                for _, row in fv_lineage_df.iterrows():
                    fv_name = row['feature_view_name']
                    fv_version = row['feature_view_version']
                    dataset_feature_views[fv_name] = fv_version
                
                if verbose:
                    print(f"Found {len(dataset_feature_views)} feature view(s) used in dataset:")
                    for fv_name, fv_version in dataset_feature_views.items():
                        print(f"  • {fv_name} v{fv_version}")
        except Exception as e:
            if verbose:
                print(f"Warning: Could not retrieve feature view lineage from dataset: {e}")
    
    # List feature views and load metadata
    if verbose:
        print(f"\nLoading feature view metadata...")
    
    # Only load the specific versions used in the dataset (if known)
    if dataset_feature_views:
        # Load only the feature views used in the dataset
        feature_view_info = {}
        for fv_name, fv_version in dataset_feature_views.items():
            try:
                fv = fs.get_feature_view(name=fv_name, version=fv_version)
                if verbose:
                    print(f"  Processing {fv_name} v{fv_version}...")
                
                # Get DDL
                table_name = f'"{fv_name}${fv_version}"'
                ddl_query = f"SELECT GET_DDL('DYNAMIC_TABLE', '{database}.{feature_store_name}.{table_name}')"
                ddl_result = session.sql(ddl_query).collect()
                
                if ddl_result:
                    ddl = ddl_result[0][0]
                    
                    # Parse columns from DDL
                    from sqlglot import parse_one
                    parsed = parse_one(ddl, dialect='snowflake')
                    main_select = parsed.expression
                    
                    fv_columns = []
                    if hasattr(main_select, 'expressions'):
                        for expr in main_select.expressions:
                            col_name = expr.alias_or_name.upper()
                            fv_columns.append(col_name)
                    
                    feature_view_info[fv_name] = {
                        'version': fv_version,
                        'description': fv.desc if hasattr(fv, 'desc') else 'No description',
                        'columns': set(fv_columns),
                        'entity': str(fv.entities) if hasattr(fv, 'entities') else 'None',
                        'ddl': ddl,
                        'all_columns': fv_columns
                    }
                    
                    if verbose:
                        print(f"    ✓ Loaded {len(fv_columns)} columns")
            except Exception as e:
                if verbose:
                    print(f"    Warning: Could not load {fv_name} v{fv_version}: {e}")
    else:
        # Fallback: load all feature views in the feature store
        if verbose:
            print(f"  Loading all feature views in feature store...")
        
        feature_views_df = fs.list_feature_views().collect()
        
        if verbose:
            print(f"  Found {len(feature_views_df)} feature views")
        
        feature_view_info = _get_feature_view_info(session, fs, feature_views_df, database, feature_store_name, verbose)
    
    # Map columns
    if verbose:
        print(f"\nMapping columns to feature views...")
    
    lineage_data = []
    
    for col_name in table_columns:
        if col_name in spine_entity_set or col_name.startswith('l_0000_'):
            # Entity join key from spine DataFrame
            lineage_data.append({
                'column_name': col_name,
                'is_label': False,
                'feature_description': 'Entity join key used to align features with spine timestamps',
                'feature_view_description': 'Spine DataFrame',
                'feature_view_name': '(spine)',
                'feature_view_version': '-',
                'feature_entity': 'CUSTOMER_INVOICE',
                'ddl_definition': f'{col_name} - Join key'
            })
        elif col_name in label_set:
            # Target label from spine DataFrame
            lineage_data.append({
                'column_name': col_name,
                'is_label': True,
                'feature_description': 'Target label for model training',
                'feature_view_description': 'Spine DataFrame',
                'feature_view_name': '(label)',
                'feature_view_version': '-',
                'feature_entity': '-',
                'ddl_definition': f'{col_name} - Target label'
            })
        else:
            found = False
            for fv_name, fv_info in feature_view_info.items():
                if col_name in fv_info['columns']:
                    # Extract DDL definition and feature description
                    ddl_def = _extract_column_from_ddl(fv_info['ddl'], col_name)
                    feature_desc = _extract_feature_description(fv_info['ddl'], col_name)
                    
                    lineage_data.append({
                        'column_name': col_name,
                        'is_label': False,
                        'feature_description': feature_desc,
                        'feature_view_description': fv_info['description'],
                        'feature_view_name': fv_name,
                        'feature_view_version': fv_info['version'],
                        'feature_entity': fv_info['entity'],
                        'ddl_definition': ddl_def
                    })
                    found = True
                    break
            
            if not found:
                lineage_data.append({
                    'column_name': col_name,
                    'is_label': False,
                    'feature_description': '',
                    'feature_view_description': 'Unknown source',
                    'feature_view_name': '(unknown)',
                    'feature_view_version': '-',
                    'feature_entity': '-',
                    'ddl_definition': col_name
                })
    
    # Create DataFrame with explicit column ordering
    result_df = pd.DataFrame(lineage_data)
    result_df = result_df[[
        'column_name',
        'is_label',
        'feature_description',
        'feature_view_name',
        'feature_view_description',
        'feature_view_version',
        'feature_entity',
        'ddl_definition'
    ]]
    
    return result_df


def print_lineage_summary(result_df: pd.DataFrame):
    """
    Print a summary of the lineage analysis results.
    
    Args:
        result_df: DataFrame returned from analyze_data_lineage()
    """
    print(f"\n{'='*80}")
    print("RESULTS")
    print('='*80 + "\n")
    
    print("Complete lineage mapping:")
    print(result_df.to_string(index=False))
    
    print(f"\n\nSummary by Feature View:")
    fv_summary = result_df[
        result_df['feature_view_name'] != '(spine)'
    ].groupby(['feature_view_name', 'feature_view_version']).size()
    
    for (fv_name, fv_version), count in fv_summary.items():
        print(f"  {fv_name} v{fv_version}: {count} columns")
    
    spine_count = len(result_df[result_df['feature_view_name'] == '(spine)'])
    print(f"\nSpine/Label columns: {spine_count}")


def save_lineage_to_csv(result_df: pd.DataFrame, output_path: str, verbose: bool = True):
    """
    Save lineage analysis results to CSV.
    
    Args:
        result_df: DataFrame returned from analyze_data_lineage()
        output_path: Path to output CSV file
        verbose: Print confirmation message
    """
    result_df.to_csv(output_path, index=False)
    if verbose:
        print(f"\nResults saved to: {output_path}")
