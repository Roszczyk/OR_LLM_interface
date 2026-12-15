from tasks_library.task_util import Task, Solution

from pathlib import Path
import json

NLP4LP_path = Path(__file__).parent / "NLP4LP"

def get_NLP4LP(only_easy : bool = False):
    assert NLP4LP_path.exists(), "Submodule NLP4LP not initiated. Run `git submodule update --init --recursive`"
    data_dir = NLP4LP_path / "data"

    def read_problem_description(problem_dir : Path):
        with open(problem_dir / "description.txt", "r") as f:
            description = f.read()
        return description

    def read_problem_paramerers(problem_dir : Path):
        with open(problem_dir / "parameters.json", "r") as f:
            parameters = f.read()
        return parameters

    def read_problem_solution(problem_dir : Path):
        with open(problem_dir / "solution.json", "r") as f:
            solution_read = json.load(f)
        return Solution(solution_read["variables"], solution_read["objective"])

    def read_difficulty(problem_dir : Path):
        with open(problem_dir / "metadata.json", "r") as f:
            metadata_read = json.load(f)
        return metadata_read["type"]

    def read_problem_info(problem_dir: Path) -> str | None:
        info_path = problem_dir / "problem_info.json"
        if not info_path.exists():
            return None
        with open(info_path, "r", encoding="utf-8") as f:
            return f.read()

    NLP4LP_tasks_list = {}

    for x in [x for x in data_dir.iterdir() if x.is_dir()]:
        try:
            if not only_easy or read_difficulty(x) == "easy":
                NLP4LP_tasks_list[x.stem] = Task(read_problem_description(x), read_problem_paramerers(x), read_problem_solution(x))
        except Exception as e:
            continue

    return NLP4LP_tasks_list

NLP4LP_EASY = get_NLP4LP(only_easy = True)