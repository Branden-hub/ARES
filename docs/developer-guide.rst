Developer guide
===============

Local development environment
-----------------------------

.. code-block:: bash

   poetry install --with dev,docs
   poetry run pre-commit install

Testing
-------

.. code-block:: bash

   poetry run pytest

Style and quality checks
------------------------

.. code-block:: bash

   poetry run pre-commit run --all-files

Continuous integration
----------------------

GitHub Actions workflows under ``.github/workflows`` run linting, unit tests, and coverage reports for each pull request. Publishing to PyPI is performed from tagged releases using the ``publish.yml`` workflow.
