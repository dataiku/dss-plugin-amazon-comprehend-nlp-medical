# Makefile variables set automatically
plugin_id=`cat plugin.json | python -c "import sys, json; print(str(json.load(sys.stdin)['id']).replace('/',''))"`
plugin_version=`cat plugin.json | python -c "import sys, json; print(str(json.load(sys.stdin)['version']).replace('/',''))"`
archive_file_name="dss-plugin-${plugin_id}-${plugin_version}.zip"


plugin:
	@echo "[START] Archiving plugin to dist/ folder..."
	@cat plugin.json | json_pp > /dev/null
	@rm -rf dist
	@mkdir dist
	@git archive -v -9 --format zip -o dist/${archive_file_name} HEAD
	@echo "[SUCCESS] Archiving plugin to dist/ folder: Done!"

unit-tests:
	@echo "[START] Running unit tests..."
	@python3 -c 'import json, sys; version = "PYTHON{}{}".format(*sys.version_info[:2]); accepted = json.load(open("code-env/python/desc.json"))["acceptedPythonInterpreters"]; sys.exit(0 if version in accepted else "{} is not in acceptedPythonInterpreters".format(version))'
	@python3 -m venv env/
	@env/bin/python -m pip install --upgrade pip
	@env/bin/python -m pip install --no-cache-dir -r tests/python/requirements.txt -r code-env/python/spec/requirements.txt
	@PYTHONPATH="$(PYTHONPATH):$(CURDIR)/python-lib" env/bin/python -m pytest -o junit_family=xunit2 --junitxml=unit.xml tests/python/unit
	@echo "[SUCCESS] Running unit tests: Done!"

integration-tests:
	@echo "[START] Running integration tests..."
	# TODO add integration tests
	@echo "[SUCCESS] Running integration tests: Done!"

tests: unit-tests integration-tests

dist-clean:
	rm -rf dist
