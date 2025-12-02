"""
Basic LLM Agent with Tool-Calling Loop

The core pattern is simple:
1. User sends a message
2. LLM responds (possibly with tool calls)
3. If tool calls exist, execute them and feed results back
4. Repeat until LLM responds without tool calls
"""

import os
import re
import subprocess
import fnmatch
import uuid
import threading
from typing import Any, Literal
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool, BaseTool
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.syntax import Syntax
from rich.table import Table


class TodoItem(BaseModel):
    content: str = Field(min_length=1, description="The imperative form describing what needs to be done")
    status: Literal["pending", "in_progress", "completed"] = Field(description="Task status")
    activeForm: str = Field(min_length=1, description="The present continuous form shown during execution")

console = Console()

load_dotenv()

DEFAULT_MODEL = "grok-code-fast-1"

SYSTEM_PROMPT_PATH = "docs/claude-code/SystemPrompt.md"

# Background shell storage
BACKGROUND_SHELLS: dict[str, dict] = {}

# Todo list storage
TODO_LIST: list[TodoItem] = []


# === TOOLS ===

@tool("Glob")
def glob_search(pattern: str, path: str = None) -> str:
    """Fast file pattern matching tool that works with any codebase size.

- Supports glob patterns like "**/*.js" or "src/**/*.ts"
- Returns matching file paths sorted by modification time
- Use this tool when you need to find files by name patterns
- When doing an open ended search that may require multiple rounds of globbing and grepping, use the Task tool instead
- You have the capability to call multiple tools in a single response. It is always better to speculatively perform multiple searches as a batch that are potentially useful

Args:
    pattern: The glob pattern to match files against
    path: The directory to search in. If not specified, the current working directory will be used. IMPORTANT: Omit this field to use the default directory. DO NOT enter "undefined" or "null" - simply omit it for the default behavior. Must be a valid directory path if provided.
    """
    import glob as glob_module
    search_path = path if path else os.getcwd()
    full_pattern = os.path.join(search_path, pattern)
    try:
        matches = glob_module.glob(full_pattern, recursive=True)
        matches = sorted(matches, key=lambda x: os.path.getmtime(x), reverse=True)
        if not matches:
            return f"No files found matching pattern: {pattern}"
        return "\n".join(matches)
    except Exception as e:
        return f"Error searching for files: {e}"


@tool("Grep")
def grep_search(
    pattern: str,
    path: str = None,
    glob: str = None,
    output_mode: str = "files_with_matches",
    context_before: int = None,
    context_after: int = None,
    context: int = None,
    line_numbers: bool = True,
    case_insensitive: bool = False,
    file_type: str = None,
    head_limit: int = None,
    multiline: bool = False,
) -> str:
    """A powerful search tool built on ripgrep.

Usage:
- ALWAYS use Grep for search tasks. NEVER invoke `grep` or `rg` as a Bash command. The Grep tool has been optimized for correct permissions and access.
- Supports full regex syntax (e.g., "log.*Error", "function\\s+\\w+")
- Filter files with glob parameter (e.g., "*.js", "**/*.tsx") or type parameter (e.g., "js", "py", "rust")
- Use Task tool for open-ended searches requiring multiple rounds
- Pattern syntax: Uses ripgrep (not grep) - literal braces need escaping (use `interface\\{\\}` to find `interface{}` in Go code)
- Multiline matching: By default patterns match within single lines only. For cross-line patterns, use `multiline: true`

Args:
    pattern: The regular expression pattern to search for in file contents
    path: File or directory to search in (rg PATH). Defaults to current working directory.
    glob: Glob pattern to filter files (e.g. "*.js", "*.{ts,tsx}") - maps to rg --glob
    output_mode: Output mode: "content" shows matching lines (supports -A/-B/-C context, -n line numbers, head_limit), "files_with_matches" shows file paths (supports head_limit), "count" shows match counts (supports head_limit). Defaults to "files_with_matches".
    context_before: Number of lines to show before each match (rg -B). Requires output_mode: "content", ignored otherwise.
    context_after: Number of lines to show after each match (rg -A). Requires output_mode: "content", ignored otherwise.
    context: Number of lines to show before and after each match (rg -C). Requires output_mode: "content", ignored otherwise.
    line_numbers: Show line numbers in output (rg -n). Requires output_mode: "content", ignored otherwise.
    case_insensitive: Case insensitive search (rg -i)
    file_type: File type to search (rg --type). Common types: js, py, rust, go, java, etc. More efficient than include for standard file types.
    head_limit: Limit output to first N lines/entries, equivalent to "| head -N". Works across all output modes.
    multiline: Enable multiline mode where . matches newlines and patterns can span lines (rg -U --multiline-dotall). Default: false.
    """
    search_path = path if path else os.getcwd()
    cmd = ["rg", pattern]

    if output_mode == "files_with_matches":
        cmd.append("-l")
    elif output_mode == "count":
        cmd.append("-c")

    if case_insensitive:
        cmd.append("-i")
    if glob:
        cmd.extend(["--glob", glob])
    if file_type:
        cmd.extend(["--type", file_type])
    if multiline:
        cmd.extend(["-U", "--multiline-dotall"])

    if output_mode == "content":
        if line_numbers:
            cmd.append("-n")
        if context_before:
            cmd.extend(["-B", str(context_before)])
        if context_after:
            cmd.extend(["-A", str(context_after)])
        if context:
            cmd.extend(["-C", str(context)])

    cmd.append(search_path)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        output = result.stdout
        if not output.strip():
            return f"No matches found for pattern: {pattern}"
        if head_limit:
            lines = output.strip().split("\n")
            output = "\n".join(lines[:head_limit])
        return output
    except FileNotFoundError:
        return "Error: ripgrep (rg) not found. Please install it first."
    except subprocess.TimeoutExpired:
        return "Error: Search timed out after 30 seconds"
    except Exception as e:
        return f"Error searching: {e}"


@tool("LS")
def ls_directory(path: str, ignore: list[str] = None) -> str:
    """Lists files and directories in a given path. The path parameter must be an absolute path, not a relative path. You can optionally provide an array of glob patterns to ignore with the ignore parameter. You should generally prefer the Glob and Grep tools, if you know which directories to search.

Args:
    path: The absolute path to the directory to list (must be absolute, not relative)
    ignore: List of glob patterns to ignore
    """
    try:
        entries = os.listdir(path)
        if ignore:
            for pattern in ignore:
                entries = [e for e in entries if not fnmatch.fnmatch(e, pattern)]
        entries.sort()
        result = []
        for entry in entries:
            full_path = os.path.join(path, entry)
            if os.path.isdir(full_path):
                result.append(f"{entry}/")
            else:
                result.append(entry)
        return "\n".join(result) if result else "(empty directory)"
    except FileNotFoundError:
        return f"Error: Directory not found: {path}"
    except PermissionError:
        return f"Error: Permission denied: {path}"
    except Exception as e:
        return f"Error listing directory: {e}"


@tool("Read")
def read_file(file_path: str, line_number: int = None, reading_mode: str = "top", limit: int = 2000) -> str:
    """Reads a file from the local filesystem. You can access any file directly by using this tool. Assume this tool is able to read all files on the machine. If the User provides a path to a file assume that path is valid. It is okay to read a file that does not exist; an error will be returned.

Usage:
- File path must be absolute, not relative
- By default, reads up to 2000 lines starting from the beginning
- You can optionally specify line offset and limit for long files
- Lines longer than 2000 characters will be truncated
- Results returned using cat -n format, with line numbers starting at 1
- You have the capability to call multiple tools in a single response
- It's always better to speculatively read multiple files as a batch that are potentially useful

Args:
    file_path: The absolute path to the file to read
    line_number: The line number to start reading from. Only provide if the file is too large to read at once
    reading_mode: The mode to read the file: 'middle', 'top', 'bottom' - middle: read limit lines with line_number as the middle line, top: read limit lines with line_number as the first line, bottom: read limit lines with line_number as the last line
    limit: The number of lines to read. Only provide if the file is too large to read at once.
    """
    try:
        with open(file_path, "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return f"Error: File not found: {file_path}"
    except PermissionError:
        return f"Error: Permission denied: {file_path}"
    except Exception as e:
        return f"Error reading file: {e}"

    total_lines = len(lines)

    if line_number is not None:
        if reading_mode == "middle":
            start = max(0, line_number - limit // 2)
        elif reading_mode == "bottom":
            start = max(0, line_number - limit)
        else:
            start = max(0, line_number - 1)
    else:
        start = 0

    end = min(start + limit, total_lines)
    selected_lines = lines[start:end]

    result = []
    for i, line in enumerate(selected_lines, start + 1):
        truncated = line.rstrip()[:2000]
        result.append(f"{i:6d}\t{truncated}")

    return "\n".join(result) if result else "(empty file)"


@tool("Bash")
def bash(command: str, timeout: int = 120000, description: str = "", run_in_background: bool = False) -> str:
    """Executes a given bash command in a persistent shell session with optional timeout, ensuring proper handling and security measures.

Before executing the command, please follow these steps:

1. Directory Verification:
   - If the command will create new directories or files, first use the LS tool to verify the parent directory exists and is the correct location
   - For example, before running "mkdir foo/bar", first use LS to check that "foo" exists and is the intended parent directory

2. Command Execution:
   - Always quote file paths that contain spaces with double quotes (e.g., cd "path with spaces/file.txt")
   - Examples of proper quoting:
     - cd "/Users/name/My Documents" (correct)
     - cd /Users/name/My Documents (incorrect - will fail)
     - python "/path/with spaces/script.py" (correct)
     - python /path/with spaces/script.py (incorrect - will fail)
   - After ensuring proper quoting, execute the command.
   - Capture the output of the command.

Usage notes:
  - The command argument is required.
  - You can specify an optional timeout in milliseconds (up to 600000ms / 10 minutes). If not specified, commands will timeout after 120000ms (2 minutes).
  - It is very helpful if you write a clear, concise description of what this command does in 5-10 words.
  - If the output exceeds 30000 characters, output will be truncated before being returned to you.
  - You can use the `run_in_background` parameter to run the command in the background, which allows you to continue working while the command runs. You can monitor the output using the Bash tool as it becomes available. Never use `run_in_background` to run 'sleep' as it will return immediately. You do not need to use '&' at the end of the command when using this parameter.
  - For time-consuming installation tools (npx create-*, npm install, etc.), use `run_in_background=true` and monitor with BashOutput. Add `-y` flags or pipe `yes |` for auto-confirmation when needed.
  - VERY IMPORTANT: You MUST avoid using search commands like `find` and `grep`. Instead use Grep, Glob, or Task to search. You MUST avoid read tools like `cat`, `head`, `tail`, and `ls`, and use Read and LS to read files.
  - If you _still_ need to run `grep`, STOP. ALWAYS USE ripgrep at `rg` first, which all Claude Code users have pre-installed.
  - When issuing multiple commands, use the ';' or '&&' operator to separate them. DO NOT use newlines (newlines are ok in quoted strings).
  - Try to maintain your current working directory throughout the session by using absolute paths and avoiding usage of `cd`. You may use `cd` if the User explicitly requests it.

Args:
    command: The command to execute
    timeout: Optional timeout in milliseconds (max 600000)
    description: Clear, concise description of what this command does in 5-10 words
    run_in_background: Set to true to run this command in the background. Use BashOutput to read the output later.
    """
    timeout_seconds = min(timeout // 1000, 600)

    if run_in_background:
        shell_id = str(uuid.uuid4())[:8]
        BACKGROUND_SHELLS[shell_id] = {
            "command": command,
            "process": None,
            "output": [],
            "output_lock": threading.Lock(),
            "status": "running",
            "description": description,
        }

        def run_bg():
            try:
                proc = subprocess.Popen(
                    command,
                    shell=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    cwd=os.getcwd(),
                )
                BACKGROUND_SHELLS[shell_id]["process"] = proc
                for line in iter(proc.stdout.readline, ""):
                    with BACKGROUND_SHELLS[shell_id]["output_lock"]:
                        BACKGROUND_SHELLS[shell_id]["output"].append(line)
                proc.wait()
                BACKGROUND_SHELLS[shell_id]["status"] = "completed"
            except Exception as e:
                BACKGROUND_SHELLS[shell_id]["status"] = f"error: {e}"

        thread = threading.Thread(target=run_bg, daemon=True)
        thread.start()
        return f"Background shell started with ID: {shell_id}"

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=os.getcwd(),
        )
        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
        if len(output) > 30000:
            output = output[:30000] + "\n... (output truncated)"
        return output if output.strip() else "(Command completed with no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout_seconds} seconds"
    except Exception as e:
        return f"Error executing command: {e}"


@tool("BashOutput")
def bash_output(bash_id: str, filter: str = None) -> str:
    """Retrieves output from a running or completed background bash shell.

- Takes a bash_id parameter identifying the shell
- Always returns only new output since the last check
- Returns stdout and stderr output along with shell status
- Supports optional regex filtering to show only lines matching a pattern
- Use this tool when you need to monitor or check the output of a long-running shell
- Shell IDs can be found using the /bashes command

Args:
    bash_id: The ID of the background shell to retrieve output from
    filter: Optional regular expression to filter the output lines. Only lines matching this regex will be included in the result. Any lines that do not match will no longer be available to read.
    """
    if bash_id not in BACKGROUND_SHELLS:
        return f"Error: Shell ID '{bash_id}' not found"

    shell = BACKGROUND_SHELLS[bash_id]
    with shell["output_lock"]:
        lines = shell["output"][:]
        shell["output"].clear()

    if filter:
        try:
            pattern = re.compile(filter)
            lines = [line for line in lines if pattern.search(line)]
        except re.error as e:
            return f"Error: Invalid regex filter: {e}"

    output = "".join(lines)
    status = shell["status"]

    if not output.strip():
        return f"Status: {status}\n(No new output)"
    return f"Status: {status}\n{output}"


@tool("KillBash")
def kill_bash(shell_id: str) -> str:
    """Kills a running background bash shell by its ID.

- Takes a shell_id parameter identifying the shell to kill
- Returns a success or failure status
- Use this tool when you need to terminate a long-running shell
- Shell IDs can be found using the /bashes command

Args:
    shell_id: The ID of the background shell to kill
    """
    if shell_id not in BACKGROUND_SHELLS:
        return f"Error: Shell ID '{shell_id}' not found"

    shell = BACKGROUND_SHELLS[shell_id]
    proc = shell.get("process")

    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
            shell["status"] = "killed"
            return f"Successfully killed shell {shell_id}"
        except subprocess.TimeoutExpired:
            proc.kill()
            shell["status"] = "force_killed"
            return f"Force killed shell {shell_id}"
        except Exception as e:
            return f"Error killing shell: {e}"
    else:
        shell["status"] = "already_stopped"
        return f"Shell {shell_id} was already stopped"


@tool("TodoWrite")
def todo_write(todos: list[dict]) -> str:
    """Use this tool to create and manage a structured task list for your current coding session. This helps you track progress, organize complex tasks, and demonstrate thoroughness to the user.

## When to Use This Tool
Use this tool proactively in these scenarios:

1. Complex multi-step tasks - When a task requires 3 or more distinct steps or actions
2. Non-trivial and complex tasks - Tasks that require careful planning or multiple operations
3. User explicitly requests todo list - When the user directly asks you to use the todo list
4. User provides multiple tasks - When users provide a list of things to be done (numbered or comma-separated)
5. After receiving new instructions - Immediately capture user requirements as todos
6. When you start working on a task - Mark it as in_progress BEFORE beginning work. Ideally you should only have one todo as in_progress at a time
7. After completing a task - Mark it as completed and add any new follow-up tasks discovered during implementation

## When NOT to Use This Tool

Skip using this tool when:
1. There is only a single, straightforward task
2. The task is trivial and tracking it provides no organizational benefit
3. The task can be completed in less than 3 trivial steps
4. The task is purely conversational or informational

## Task States and Management

1. **Task States**: Use these states to track progress:
   - pending: Task not yet started
   - in_progress: Currently working on (limit to ONE task at a time)
   - completed: Task finished successfully

2. **Task Management**:
   - Update task status in real-time as you work
   - Mark tasks complete IMMEDIATELY after finishing (don't batch completions)
   - Exactly ONE task must be in_progress at any time (not less, not more)
   - Complete current tasks before starting new ones

Args:
    todos: The updated todo list. Each item must have: content (imperative form like "Run tests"), status ("pending"/"in_progress"/"completed"), activeForm (continuous form like "Running tests")
    """
    # What bhre ? BTVN !!!!
    return ""


@tool("Write")
def write_file(file_path: str, content: str) -> str:
    """Writes a file to the local filesystem.

Usage:
- This tool will overwrite the existing file if there is one at the provided path.
- If this is an existing file, you MUST use the Read tool first to read the file's contents. This tool will fail if you did not read the file first.
- ALWAYS prefer editing existing files in the codebase. NEVER write new files unless explicitly required.
- NEVER proactively create documentation files (*.md) or README files. Only create documentation files if explicitly requested by the User.
- Only use emojis if the user explicitly requests it. Avoid writing emojis to files unless asked.

Args:
    file_path: The absolute path to the file to write (must be absolute, not relative)
    content: The content to write to the file
    """
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "w") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to {file_path}"
    except Exception as e:
        return f"Error writing file: {e}"


@tool("Edit")
def edit_file(file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    """Performs exact string replacements in files.

Usage:
- You must use your Read tool at least once in the conversation before editing. This tool will error if you attempt an edit without reading the file.
- When editing text from Read tool output, ensure you preserve the exact indentation (tabs/spaces) as it appears AFTER the line number prefix. The line number prefix format is: spaces + line number + tab. Everything after that tab is the actual file content to match. Never include any part of the line number prefix in the old_string or new_string.
- ALWAYS prefer editing existing files in the codebase. NEVER write new files unless explicitly required.
- Only use emojis if the user explicitly requests it. Avoid adding emojis to files unless asked.
- The edit will FAIL if `old_string` is not unique in the file. Either provide a larger string with more surrounding context to make it unique or use `replace_all` to change every instance of `old_string`.
- Use `replace_all` for replacing and renaming strings across the file. This parameter is useful if you want to rename a variable for instance.

Args:
    file_path: The absolute path to the file to modify
    old_string: The text to replace
    new_string: The text to replace it with (must be different from old_string)
    replace_all: Replace all occurences of old_string (default false)
    """
    if old_string == new_string:
        return "Error: old_string and new_string must be different"

    try:
        with open(file_path, "r") as f:
            content = f.read()
    except FileNotFoundError:
        return f"Error: File not found: {file_path}"
    except Exception as e:
        return f"Error reading file: {e}"

    count = content.count(old_string)
    if count == 0:
        return f"Error: old_string not found in {file_path}"
    if count > 1 and not replace_all:
        return f"Error: old_string found {count} times in {file_path}. Provide more context to make it unique, or set replace_all=True"

    if replace_all:
        new_content = content.replace(old_string, new_string)
        replacements = count
    else:
        new_content = content.replace(old_string, new_string, 1)
        replacements = 1

    try:
        with open(file_path, "w") as f:
            f.write(new_content)
        return f"Successfully made {replacements} replacement(s) in {file_path}"
    except Exception as e:
        return f"Error writing file: {e}"


# === AGENT ===

class SimpleAgent:
    """A minimal agent that uses tools to accomplish tasks."""

    def __init__(
        self,
        system_prompt: str,
        tools: list[BaseTool],
        model_name: str = DEFAULT_MODEL,
    ):
        self.tools_map: dict[str, BaseTool] = {tool.name: tool for tool in tools}
        llm = init_chat_model(model_name)
        self.llm_with_tools = llm.bind_tools(tools)
        self.messages: list[Any] = [SystemMessage(content=system_prompt)]

    def chat(self, user_input: str) -> str:
        """Process a user message and return the agent's response."""
        self.messages.append(HumanMessage(content=user_input))
        console.print(Panel(user_input, title="[bold cyan]USER[/bold cyan]", border_style="cyan"))

        response = self.llm_with_tools.invoke(self.messages)
        self.messages.append(response)

        if response.content:
            console.print(f"[dim]LLM:[/dim] {response.content[:200]}{'...' if len(response.content) > 200 else ''}")
        if hasattr(response, "tool_calls") and response.tool_calls:
            console.print(f"[yellow]Tool calls: {len(response.tool_calls)}[/yellow]")

        loop_count = 0
        while hasattr(response, "tool_calls") and response.tool_calls:
            loop_count += 1
            console.rule(f"[bold yellow]Tool Loop #{loop_count}[/bold yellow]", style="yellow")

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]

                console.print(f"\n[bold green]▶ {tool_name}[/bold green]")
                args_str = str(tool_args)
                if len(args_str) > 300:
                    args_str = args_str[:300] + "..."
                console.print(f"  [dim]Args:[/dim] {args_str}")

                if tool_name in self.tools_map:
                    result = self.tools_map[tool_name].invoke(tool_args)
                else:
                    result = f"Error: Unknown tool '{tool_name}'"

                result_str = str(result)
                if len(result_str) > 500:
                    result_preview = result_str[:500] + "..."
                else:
                    result_preview = result_str
                console.print(Panel(result_preview, title=f"[blue]{tool_name} Result[/blue]", border_style="blue", padding=(0, 1)))

                self.messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_id)
                )

            response = self.llm_with_tools.invoke(self.messages)
            self.messages.append(response)

            if response.content:
                content_preview = response.content[:300] + "..." if len(response.content) > 300 else response.content
                console.print(f"[dim]LLM Response:[/dim] {content_preview}")
            if hasattr(response, "tool_calls") and response.tool_calls:
                console.print(f"[yellow]More tool calls: {len(response.tool_calls)}[/yellow]")

        console.print(Panel(response.content or "(empty)", title="[bold green]FINAL RESPONSE[/bold green]", border_style="green"))
        return response.content

    def reset(self):
        """Clear conversation history, keeping only system prompt."""
        self.messages = [self.messages[0]]


# === MAIN ===

def load_system_prompt() -> str:
    """Load system prompt from file."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(script_dir, SYSTEM_PROMPT_PATH)
    try:
        with open(prompt_path, "r") as f:
            return f.read()
    except FileNotFoundError:
        print(f"Warning: System prompt not found at {prompt_path}, using default")
        return "You are a helpful coding assistant."


def main():
    system_prompt = load_system_prompt()
    agent = SimpleAgent(
        system_prompt=system_prompt,
        tools=[glob_search, grep_search, ls_directory, read_file, bash, bash_output, kill_bash, todo_write, write_file, edit_file],
        model_name=DEFAULT_MODEL,
    )

    print("Basic Agent Ready! Type 'quit' to exit, 'reset' to clear history.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("Goodbye!")
            break
        if user_input.lower() == "reset":
            agent.reset()
            print("Conversation reset.\n")
            continue

        response = agent.chat(user_input)
        print(f"\nAgent: {response}\n")


if __name__ == "__main__":
    main()
