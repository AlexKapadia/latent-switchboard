from hypothesis import settings
from hypothesis.configuration import set_hypothesis_home_dir

# Fixed examples on every run, and nothing written into the repository.
settings.register_profile("repo", derandomize=True, database=None)
settings.load_profile("repo")
set_hypothesis_home_dir("runs/.hypothesis")
