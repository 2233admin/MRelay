# SPDX-License-Identifier: GPL-3.0-only
"""Shared, non-executing SKILL.md conventions for Studio and MRelay."""
import re
import shlex


def tool_list(value, error=ValueError):
    if not isinstance(value, str):
        raise error("Expected tool names")
    value = value.strip()
    if value.startswith("["):
        if not value.endswith("]"):
            raise error("Unclosed tool list")
        value = value[1:-1]
    # Preserve spaces and commas inside permission patterns like Bash(git diff *).
    items = []
    for match in re.finditer(r"""'[^']*'|"[^"]*"|[^\s,()\[\]'"]+(?:\([^()]*\))?|[\s,]+|.""", value):
        token = match.group()
        if not token.strip(", \t\r\n"):
            continue
        token = token.strip("'\u0022")
        if not re.fullmatch(r"[\w.:-]+(?:\([^()]*\))?", token):
            raise error("Invalid tool name or permission pattern")
        items.append(token)
    return tuple(dict.fromkeys(items))


def prepare(header, body, directory, parse, error):
    """Normalize list fields before the existing strict scalar parser."""
    lines = header.splitlines()
    output = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        key, colon, value = line.partition(":")
        if colon and key in ("allowed-tools", "disallowed-tools"):
            value = value.strip()
            if not value:
                items = []
                while index < len(lines):
                    row = lines[index].strip()
                    if not row or row.startswith("#"):
                        index += 1
                        continue
                    if not row.startswith("- "):
                        break
                    items.append(row[2:].split(" #", 1)[0].strip())
                    index += 1
                value = ", ".join(items)
            value = value.split(" #", 1)[0].strip()
            if value.startswith(('"', "'")) and value.count(value[0]) == 2 and value.endswith(value[0]):
                value = value[1:-1]
            line = key + ": " + " ".join(tool_list(value, error))
        output.append(line)
    values = parse("\n".join(output))
    values.setdefault("name", directory)
    values.setdefault("description", body.split("\n\n", 1)[0].strip("# ").replace("\n", " ")[:512])
    for key in ("disable-model-invocation", "user-invocable"):
        if key in values and not isinstance(values[key], bool):
            raise error(f"{key} must be true or false")
    return values


_ARG = re.compile(r"\$ARGUMENTS(?:\[(\d+)\])?(?!\w)|\$(\d+)\b|\$\{CLAUDE_SKILL_DIR\}")


def expand_body(definition, arguments):
    try:
        words = shlex.split(arguments)
    except ValueError:
        words = arguments.split()

    def replace(match):
        if match.group() == "${CLAUDE_SKILL_DIR}":
            return str(definition.root)
        index = match[1] or match[2]
        if index is None:
            return arguments
        return words[int(index)] if len(index) < 9 and int(index) < len(words) else ""

    return _ARG.sub(replace, definition.instructions)
