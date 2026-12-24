from sqlalchemy.orm import Session
from uuid import UUID
from backend.database.models import Project
from backend.project_manager import (
    create_project_directory,
    delete_project_directory,
)

# pridá projekt do databázy, uloží a obnoví ho / add the project to the database, commit and refresh it
def create_project(db: Session):
    project = Project()
    project_directory = None

    try:
        db.add(project)
        db.flush()
        project_directory = create_project_directory(project.id)
        db.commit()
    except Exception:
        db.rollback()
        if project_directory is not None:
            delete_project_directory(project_directory)
        raise
    db.refresh(project)
    
    return project

def get_project(db: Session, project_id: UUID):
    return db.get(Project, project_id)


