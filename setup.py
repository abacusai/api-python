import os

from setuptools import find_packages, setup


__version__ = '1.4.125'

# requirements.txt carries the same list for the api-python repo; keep the two in step.
# Floors are the oldest versions sdk-test.yml has exercised. requests is split by python
# because 2.32.x (the netrc credential-leak and verify=False fixes) needs 3.8+, and 3.7
# tops out at 2.31.
INSTALL_REQUIRES = [
    'packaging>=20.1',
    'requests>=2.32.4; python_version >= "3.8"',
    'requests>=2.31; python_version < "3.8"',
    'pandas>=1.3.5',
    'fastavro>=1.8.0',
    'typing_inspect; python_version < "3.8"',
]

# The publish script builds from the api-python checkout, which has the README; the
# internal build (python_client_build.py) does not, and only loses the PyPI description.
README_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'README.md')
LONG_DESCRIPTION = open(README_PATH, encoding='utf-8').read() if os.path.exists(README_PATH) else ''


setup(name='abacusai',
      version=__version__,
      description='Abacus.AI Python Client Library',
      url='https://github.com/abacusai/api-python',
      author='Abacus.AI',
      author_email='dev@abacus.ai',
      license='MIT',
      packages=find_packages(),
      long_description=LONG_DESCRIPTION,
      long_description_content_type='text/markdown',
      python_requires='>=3.7',
      install_requires=INSTALL_REQUIRES,
      extras_require={'async': ['aiohttp>=3.8']},
      zip_safe=True,
      include_package_data=True,
      classifiers=[
          'Development Status :: 5 - Production/Stable',
          'Intended Audience :: Developers',
          'Topic :: Utilities',
          'Programming Language :: Python :: 3',
          'Programming Language :: Python :: 3.8',
          'Programming Language :: Python :: 3.9',
          'Programming Language :: Python :: 3.10',
          'Programming Language :: Python :: 3.11',
          'Programming Language :: Python :: 3.12',
          'Programming Language :: Python :: 3.13',
          'Programming Language :: Python :: 3.14',
          'Programming Language :: Python :: 3.15',
      ])
