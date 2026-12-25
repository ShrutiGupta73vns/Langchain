from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str = 'gupta'   # like this we can pass default value 
    age: Optional[int] = None # also have to tell if its optional then what would be the value 
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description='a decimal value  ')

new_Student = {'name' : 'shruti'}

#** unpacks a dictionary into keyword arguments: each key becomes an argument name and each value becomes that argument's value

student  = Student(**new_Student)