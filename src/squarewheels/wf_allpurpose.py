# Workflow: all-purpose =======================================================

## Dependency -----------------------------------------------------------------
import logging

from .ms_chat import post_clean, thread_master_append, thread_master_to_prompt

## Logging --------------------------------------------------------------------
logger = logging.getLogger(__name__)


## Running pre-defined thread =================================================
### Ask LLM a series of questions on one theme --------------------------------
def runLLM_theme_and_questions(client, model, system, qset):
    """Ask LLM a series of questions on one theme, one by one in the same thread.

    Args:
        client: OpenAI-compatible LLM client, which should have `client.chat.completions.create()` method.
        model: Name of the model to be used, which should be valid and loaded.
        theme: The theme of the series of questions, used as system prompt.
        qset: Question set. List of one or more dicts, each with 'field' (used as the speaker) and 'question'.
            "assistant" is a preserved word and not allowed as a value of 'field' (logged as an error).

    Returns:
        thread_master: Thread of the questions and answers.
    """
    thread_master = thread_master_append(
        thread_master=[],
        speaker="system",
        speaker_message=system
    )

    # Ask questions in pre-defined list
    for question in qset:

        if question['field'] == "assistant":
            logger.error("Invalid question field.")

        thread_master = thread_master_append(
            thread_master,
            speaker=question['field'],
            speaker_message=post_clean(question['question'], speaker=question['field']),
            print_post=False,
            )

        # Construct a prompt
        thread_prompt = thread_master_to_prompt(
            thread_master=thread_master,
            speaker_current="assistant",
            fmt_dialog=False
            )

        # Generate responses
        speaker_response = client.chat.completions.create(
            model=model,
            messages=thread_prompt
            )

        # Append the response
        thread_master = thread_master_append(
            thread_master,
            speaker="assistant",
            speaker_message=post_clean(speaker_response.choices[0].message.content, "assistant"),
            print_post=False,
            )

    return(thread_master)
