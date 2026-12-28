"""Serve a real SDK catalog over stdio, including YAML 1.2 and escaped filenames."""

from mcp.extensions.skills.catalog import SkillCatalog
from mcp.extensions.skills.server import Skills
from mcp.server.mcpserver import MCPServer

if __name__ == "__main__":
    catalog = SkillCatalog(
        {
            "team/sample/SKILL.md": (
                "---\nname: sample\ndescription: Review a sample\nlicense: yes\n"
                "allowed-tools: shell\n---\n\nRead the notes.\n"
            ),
            "team/sample/references/field notes.txt": "Notes here.",
        }
    )
    MCPServer("skills", extensions=[Skills(catalog)]).run(transport="stdio")
