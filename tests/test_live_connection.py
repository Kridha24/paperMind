"""Secure connection verification script for Neo4j AuraDB.
Checks connectivity and runs read-only inspection without printing secrets.
"""

import os
from src.config import get_config
from src.graph.client import get_graph_service


def verify_aura_connection():
    config = get_config(reload=True)
    service = get_graph_service()

    if not os.path.exists(".env"):
        return {
            "has_env_file": False,
            "connected": False,
            "reason": "The .env file was not found in the project root directory.",
        }

    if not config.has_neo4j_credentials:
        return {
            "has_env_file": True,
            "connected": False,
            "reason": "The .env file is present, but NEO4J_URI or NEO4J_PASSWORD appears to be unset or set to placeholder values.",
        }

    is_live = service.is_using_live_neo4j()
    if not is_live:
        return {
            "has_env_file": True,
            "connected": False,
            "reason": "Driver failed to verify connectivity to the provided Neo4j URI.",
        }

    schema_info = service.inspect_graph_schema()
    return {
        "has_env_file": True,
        "connected": True,
        "uri": config.neo4j_uri,
        "database": config.neo4j_database,
        "schema_info": schema_info,
    }


if __name__ == "__main__":
    res = verify_aura_connection()
    print("Status:", "CONNECTED" if res.get("connected") else "NOT CONNECTED")
    print("Reason / Info:", res.get("reason", "Live connection verified successfully."))
    if res.get("schema_info"):
        print("Nodes in DB:", res["schema_info"].get("node_count"))
        print("Relationships in DB:", res["schema_info"].get("relationship_count"))
        print("Labels:", res["schema_info"].get("labels"))
        print("Relationship Types:", res["schema_info"].get("relationship_types"))
