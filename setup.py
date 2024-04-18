#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import io
from glob import glob
from os.path import basename, dirname, join, splitext

from setuptools import find_packages, setup


# Function to read the contents of requirements.txt
def read_requirements():
    """Read requirements.txt, returning a list of dependencies.

    Returns
    -------
    list of str
        List containing the names of the required packages.
    """
    with open('requirements.txt', encoding='utf-8') as file:
        return file.read().splitlines()


def read(*names, **kwargs):
    with io.open(join(dirname(__file__), *names), encoding=kwargs.get('encoding', 'utf8')) as fh:
        return fh.read()


# Read the contents of your README file
with open('README.pypi.md', 'r', encoding='utf-8') as f:
    long_description = f.read()


setup(
    name='fintda',
    version='2024.2.3',
    description='An example package. Generated with cookiecutter-pylibrary.',
    author='Ismail Baris',
    author_email='i.baris@outlook.de',
    url='https://github.com/ibaris/finance-tda',
    long_description=long_description,
    long_description_content_type='text/markdown',
    packages=find_packages('src'),
    package_dir={'': 'src'},
    install_requires=read_requirements(),  # Required packages
    py_modules=[splitext(basename(path))[0] for path in glob('src/*.py')],
    include_package_data=True,
    zip_safe=False,
    classifiers=[
        # complete classifier list: http://pypi.python.org/pypi?%3Aaction=list_classifiers
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Developers',
        'Operating System :: Unix',
        'Operating System :: POSIX',
        'Operating System :: Microsoft :: Windows',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3 :: Only',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: Implementation :: CPython',
        'Programming Language :: Python :: Implementation :: PyPy',
        # uncomment if you test on these interpreters:
        # 'Programming Language :: Python :: Implementation :: IronPython',
        # 'Programming Language :: Python :: Implementation :: Jython',
        # 'Programming Language :: Python :: Implementation :: Stackless',
        'Topic :: Utilities',
    ],
    project_urls={
        'Documentation': 'https://finance-tda.readthedocs.io/',
        'Changelog': 'https://github.com/ibaris/finance-tda/blob/main/src/.info/CHANGELOG.md',
        'Issue Tracker': 'https://github.com/ibaris/finance-tda/issues',
    },
    keywords=[
        # eg: 'keyword1', 'keyword2', 'keyword3',
    ],
    python_requires='>=3.7',
    extras_require={
        # eg:
        #   'rst': ['docutils>=0.11'],
        #   ':python_version=="2.6"': ['argparse'],
    },
    entry_points={
        'console_scripts': [
            'ftda = fintda.cli:main',
        ]
    },
)
