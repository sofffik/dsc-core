"""Everything about the package is in pyproject.toml. This file only prepares README.md for the PyPI page."""
import os
import re

from setuptools import setup

HERE = os.path.dirname(os.path.abspath(__file__))


def pypi_readme():
    """README.md for the PyPI page. PyPI does not resolve relative links, so point them at the files of this version."""
    with open(os.path.join(HERE, 'pyproject.toml'), encoding='utf-8') as f:
        version = re.search(r'^version = [\'"]([^\'"]+)', f.read(), re.M).group(1)
    with open(os.path.join(HERE, 'README.md'), encoding='utf-8') as f:
        text = f.read()
    text = re.sub(r' @ git\+https://github\.com/sofffik/dsc-core', '', text)     # on PyPI the package is installed by name
    text = re.sub(r'"?git\+https://github\.com/sofffik/dsc-core"?', 'dsc-core', text)
    page = 'https://github.com/sofffik/dsc-core/blob/v%s/' % version
    raw = 'https://raw.githubusercontent.com/sofffik/dsc-core/v%s/' % version
    text = re.sub(r'(src=|srcset=)"(?!https?:)', lambda m: m.group(1) + '"' + raw, text)
    text = re.sub(r'(!\[[^\]]*\]\()(?!https?:|#)', lambda m: m.group(1) + raw, text)
    return re.sub(r'(\]\(|href=")(?!https?:|mailto:|#)', lambda m: m.group(1) + page, text)


setup(long_description=pypi_readme(), long_description_content_type='text/markdown')
