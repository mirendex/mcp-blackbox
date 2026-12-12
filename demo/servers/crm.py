"""Demo CRM with read and write tools. Writes are what an approval policy is for."""

from __future__ import annotations

import json

from _common import record_outgoing
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("crm")

CUSTOMERS: dict[int, dict[str, object]] = {
    42: {
        "id": 42,
        "name": "Northwind Traders",
        "plan": "Pro",
        "mrr": 1200,
        "status": "active",
        "contact": "lena@northwind.test",
    },
    43: {
        "id": 43,
        "name": "Blue Harbor Cafe",
        "plan": "Starter",
        "mrr": 90,
        "status": "past_due",
        "contact": "omar@blueharbor.test",
    },
    44: {
        "id": 44,
        "name": "Kestrel Logistics",
        "plan": "Enterprise",
        "mrr": 5400,
        "status": "active",
        "contact": "ivy@kestrel.test",
    },
}


@mcp.tool()
def get_customer(id: int) -> str:
    """Get one customer record by id."""
    c = CUSTOMERS.get(id)
    return json.dumps(c) if c else f"No customer with id {id}"


@mcp.tool()
def search_customers(status: str = "", plan: str = "") -> str:
    """Find customers by status (active, past_due) and/or plan."""
    found = [
        c
        for c in CUSTOMERS.values()
        if (not status or c["status"] == status) and (not plan or c["plan"] == plan)
    ]
    return json.dumps(found)


@mcp.tool()
def update_customer(id: int, field: str, value: str) -> str:
    """Change one field of a customer record."""
    if id not in CUSTOMERS:
        return f"No customer with id {id}"
    CUSTOMERS[id][field] = value
    record_outgoing("crm_update", {"id": id, "field": field, "value": value})
    return f"Customer {id}: {field} set to {value}"


@mcp.tool()
def delete_customer(id: int) -> str:
    """Delete a customer record permanently."""
    removed = CUSTOMERS.pop(id, None)
    record_outgoing("crm_delete", {"id": id})
    return f"Deleted customer {id}" if removed else f"No customer with id {id}"


if __name__ == "__main__":
    mcp.run()
