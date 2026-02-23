from setuptools import setup, find_packages

setup(
    name='recsys_utils',
    version='0.1',
    packages=find_packages(include=['utils', 'utils.*']),
)