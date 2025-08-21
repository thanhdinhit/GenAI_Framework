"""
Prompt templates and management.
"""
import yaml
from typing import Dict, Any, List, Optional
from pathlib import Path
import logging
from string import Template

logger = logging.getLogger(__name__)


class PromptTemplate:
    """A template for generating prompts with variable substitution."""
    
    def __init__(self, name: str, system: str = "", user: str = "", metadata: Optional[Dict[str, Any]] = None):
        """
        Initialize a prompt template.
        
        Args:
            name: Template name
            system: System message template
            user: User message template
            metadata: Optional metadata for the template
        """
        self.name = name
        self.system = system
        self.user = user
        self.metadata = metadata or {}
        
        # Create Template objects for variable substitution
        self._system_template = Template(system) if system else None
        self._user_template = Template(user) if user else None
    
    def format(self, **kwargs) -> Dict[str, str]:
        """
        Format the template with provided variables.
        
        Args:
            **kwargs: Variables to substitute in the template
            
        Returns:
            Dictionary with formatted system and user messages
        """
        result = {}
        
        if self._system_template:
            try:
                result['system'] = self._system_template.substitute(**kwargs)
            except KeyError as e:
                logger.error(f"Missing variable {e} for system template in {self.name}")
                raise
        
        if self._user_template:
            try:
                result['user'] = self._user_template.substitute(**kwargs)
            except KeyError as e:
                logger.error(f"Missing variable {e} for user template in {self.name}")
                raise
        
        return result
    
    def get_variables(self) -> List[str]:
        """
        Get list of variables used in the template.
        
        Returns:
            List of variable names
        """
        variables = set()
        
        # Extract variables from system template
        if self._system_template:
            try:
                self._system_template.substitute()
            except KeyError as e:
                # Template.substitute raises KeyError with variable names
                variables.update(str(e).strip("'").split("', '"))
            except ValueError:
                # Extract variables manually if needed
                import re
                variables.update(re.findall(r'\$\{(\w+)\}|\$(\w+)', self.system))
        
        # Extract variables from user template
        if self._user_template:
            try:
                self._user_template.substitute()
            except KeyError as e:
                variables.update(str(e).strip("'").split("', '"))
            except ValueError:
                import re
                variables.update(re.findall(r'\$\{(\w+)\}|\$(\w+)', self.user))
        
        return list(variables)
    
    def validate_variables(self, **kwargs) -> bool:
        """
        Validate that all required variables are provided.
        
        Args:
            **kwargs: Variables to validate
            
        Returns:
            True if all variables are provided, False otherwise
        """
        required_vars = set(self.get_variables())
        provided_vars = set(kwargs.keys())
        
        missing_vars = required_vars - provided_vars
        if missing_vars:
            logger.warning(f"Missing variables for template {self.name}: {missing_vars}")
            return False
        
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert template to dictionary representation."""
        return {
            'name': self.name,
            'system': self.system,
            'user': self.user,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptTemplate':
        """Create template from dictionary representation."""
        return cls(
            name=data['name'],
            system=data.get('system', ''),
            user=data.get('user', ''),
            metadata=data.get('metadata', {})
        )


class PromptManager:
    """Manager for loading and organizing prompt templates."""
    
    def __init__(self, template_file: Optional[str] = None):
        """
        Initialize the prompt manager.
        
        Args:
            template_file: Path to YAML file containing templates
        """
        self.templates: Dict[str, PromptTemplate] = {}
        
        if template_file:
            self.load_templates(template_file)
    
    def load_templates(self, template_file: str):
        """
        Load templates from a YAML file.
        
        Args:
            template_file: Path to YAML file
        """
        try:
            with open(template_file, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            # Load individual templates
            templates_data = data.get('templates', {})
            for name, template_info in templates_data.items():
                template = PromptTemplate(
                    name=name,
                    system=template_info.get('system', ''),
                    user=template_info.get('user', ''),
                    metadata=template_info.get('metadata', {})
                )
                self.templates[name] = template
            
            logger.info(f"Loaded {len(self.templates)} templates from {template_file}")
            
        except Exception as e:
            logger.error(f"Error loading templates from {template_file}: {str(e)}")
            raise
    
    def add_template(self, template: PromptTemplate):
        """
        Add a template to the manager.
        
        Args:
            template: PromptTemplate to add
        """
        self.templates[template.name] = template
        logger.info(f"Added template: {template.name}")
    
    def get_template(self, name: str) -> Optional[PromptTemplate]:
        """
        Get a template by name.
        
        Args:
            name: Template name
            
        Returns:
            PromptTemplate if found, None otherwise
        """
        return self.templates.get(name)
    
    def remove_template(self, name: str) -> bool:
        """
        Remove a template by name.
        
        Args:
            name: Template name
            
        Returns:
            True if removed, False if not found
        """
        if name in self.templates:
            del self.templates[name]
            logger.info(f"Removed template: {name}")
            return True
        return False
    
    def list_templates(self) -> List[str]:
        """
        Get list of all template names.
        
        Returns:
            List of template names
        """
        return list(self.templates.keys())
    
    def search_templates(self, keyword: str) -> List[str]:
        """
        Search for templates containing a keyword.
        
        Args:
            keyword: Keyword to search for
            
        Returns:
            List of matching template names
        """
        matches = []
        keyword_lower = keyword.lower()
        
        for name, template in self.templates.items():
            # Search in name, system message, and user message
            if (keyword_lower in name.lower() or 
                keyword_lower in template.system.lower() or 
                keyword_lower in template.user.lower()):
                matches.append(name)
        
        return matches
    
    def export_templates(self, output_file: str):
        """
        Export all templates to a YAML file.
        
        Args:
            output_file: Path to output YAML file
        """
        try:
            export_data = {
                'templates': {
                    name: template.to_dict()
                    for name, template in self.templates.items()
                }
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                yaml.dump(export_data, f, default_flow_style=False, allow_unicode=True)
            
            logger.info(f"Exported {len(self.templates)} templates to {output_file}")
            
        except Exception as e:
            logger.error(f"Error exporting templates to {output_file}: {str(e)}")
            raise
    
    def get_template_info(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a template.
        
        Args:
            name: Template name
            
        Returns:
            Dictionary with template information
        """
        template = self.get_template(name)
        if not template:
            return None
        
        return {
            'name': template.name,
            'variables': template.get_variables(),
            'has_system': bool(template.system),
            'has_user': bool(template.user),
            'metadata': template.metadata,
            'system_length': len(template.system),
            'user_length': len(template.user)
        }
