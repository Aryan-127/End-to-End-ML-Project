from setuptools import setup,find_packages
from typing import List 
hypen_e = "-e ."
def get_packages(file:str)->List:
    '''
    This function return list of required packages to be installed
    '''
    requirements = []
    with open(file,mode='r') as f:
        requirements = f.readlines()
        requirements = [line.replace("\n","") for line in requirements]
    if hypen_e in requirements:
        requirements.remove(hypen_e)
setup(
    name="ML-Project",
    version = "0.1.0",
    author="Aryan",
    author_email="aryupatel113@gmail.com",
    packages=find_packages(),
    intall_requires=get_packages('requirements.txt')
)