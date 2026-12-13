import logging
from dotenv import load_dotenv
from dash import html
from flask import session
from fast_dash import FastDash, dcc, dmc, Chat
import os
from tools import load_dict_from_json, get_str_template, ChatAgent, load_knowledge_base

from tools.session_history import CookieHistory

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# load API keys
load_dotenv()

template_kwargs_path = './res/templates/template_kwargs.json'
template_kwargs = load_dict_from_json(template_kwargs_path)
name = template_kwargs['name']
website = template_kwargs['website']
answer_suffix = f"Visit {website} for more information."

about_template_path = './res/templates/about.txt'
about_template = get_str_template(about_template_path)
about = about_template.substitute(**template_kwargs)

system_message_template_path = './res/templates/system_message_prompt.txt'
system_message_template = get_str_template(system_message_template_path)
system_message_prompt = system_message_template.substitute(**template_kwargs)

documents_info_path = './res/data/documents_info.json'
documents_info = load_dict_from_json(documents_info_path)

# Model comes from the CHATBOT_MODEL env var (default in tools/chat_agent.py).
agent_executor = ChatAgent(system_prompt=system_message_prompt,
                           knowledge_base=load_knowledge_base(documents_info))

# Define components

query_component = dmc.Textarea(
    placeholder=f"Write your query about {name} here",
    autosize=True,
    minRows=4,
    required=True,
    description=f"Ask anything about {name}",
)

answer_component = dcc.Markdown(
    style={"text-align": "left", "padding": "1%"}, link_target="_blank"
)


def ask_the_resume_chatbot(
        query: query_component,
) -> Chat:
    """
    Ask questions about applicant's qualification and experience.
    """

    if not query:
        answer = "Did you forget writing your query in the query box?"

    else:

        # Chat history lives in the signed session cookie (no database needed).
        agent_executor.memory = CookieHistory(session)

        # Generate a response
        try:
            result = agent_executor({"input": query})
        except Exception:
            logger.exception("Chatbot request failed")
            return dict(query=query, response="Sorry, the chatbot is temporarily unavailable. "
                                              f"Please try again later or visit {website}.")

        answer = result["output"]

        answer = f"""{answer}

        {answer_suffix}
        """

    chat = dict(query=query, response=answer)

    return chat



# Build app (this is all it takes!). Fast Dash understands what it needs to do.
app = FastDash(
    ask_the_resume_chatbot,
    github_url=template_kwargs.get("github_url", "https://github.com/"),
    linkedin_url=template_kwargs.get("linkedin_url", "https://www.linkedin.com/"),
    about=about
)
# TODO: Only display when mobile detected.
app.layout_object.inputs.append(dmc.Alert('Scroll down to see response if using mobile device.'))

server = app.server
server.config["SECRET_KEY"] = os.environ['FLASK_SECRET_KEY']

if __name__ == "__main__":
    app.run()
