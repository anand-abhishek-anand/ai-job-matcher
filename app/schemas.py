from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ---------- resume schema (the structured-output target) ----------
class Experience(BaseModel):
    title: str = Field(description="Job title exactly as written")
    company: str
    location: Optional[str] = None
    start_date: Optional[str] = Field(None, description="As written, e.g. 'Jan 2021' or '2021'")
    end_date: Optional[str] = Field(None, description="As written; 'Present' if current")
    highlights: List[str] = Field(default_factory=list, description="Key achievements, max 5")


class Education(BaseModel):
    institution: str
    degree: Optional[str] = None
    field_of_study: Optional[str] = None
    graduation_year: Optional[int] = None


class ResumeProfile(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    summary: Optional[str] = Field(None, description="1-2 sentence professional summary")
    total_years_experience: Optional[float] = Field(
        None, description="Total years of professional (non-internship) experience"
    )
    skills: List[str] = Field(default_factory=list, description="Technical and professional skills")
    experience: List[Experience] = Field(default_factory=list)
    education: List[Education] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    desired_roles: List[str] = Field(
        default_factory=list, description="Target roles if stated or clearly implied by the objective"
    )


# ---------- API request bodies ----------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: Optional[str] = None


class PreferenceIn(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    value: str = Field(min_length=1, max_length=500)


class JobIn(BaseModel):
    job_id: str
    title: str
    description: str
    company_name: Optional[str] = None
    location: Optional[str] = None
    skills_desc: Optional[str] = None
    formatted_experience_level: Optional[str] = None
    formatted_work_type: Optional[str] = None
    remote_allowed: Optional[bool] = None
    min_salary: Optional[float] = None
    max_salary: Optional[float] = None
    pay_period: Optional[str] = None
    job_posting_url: Optional[str] = None
