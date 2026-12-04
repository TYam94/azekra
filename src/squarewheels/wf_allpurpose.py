# Workflow: all-purpose =======================================================

## Dependency -----------------------------------------------------------------
import logging

from .ms_chat import post_clean, thread_master_append, thread_create_response

## Logging --------------------------------------------------------------------
logger = logging.getLogger(__name__)


## Running pre-defined thread =================================================
### Ask LLM a series of questions on one theme --------------------------------
def runLLM_theme_and_questions(client, model, system_message, set_question, separate=False):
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
        speaker_message=system_message
    )

    set_answered = []

    # Ask questions in pre-defined list
    for question in set_question:

        if question['field'] == "assistant":
            logger.error("Invalid question field.")

        # Refresh if separate mode were turned on
        if separate:
            print("Separate mode is set: Thread refreshment was invoked.")
            thread_master = thread_master_append(
                thread_master=[],
                speaker="system",
                speaker_message=system_message,
                print_post=False
            )

        thread_master = thread_master_append(
            thread_master,
            speaker=question['field'],
            speaker_message=post_clean(question['question'], speaker=question['field'])
        )

        # Create next response
        thread_master = thread_create_response(
            client=client,
            model=model,
            thread_master=thread_master,
            speaker_current="assistant",
            fmt_dialog=False
        )

        set_answered.append({
            'field': question['field'],
            'question': question['question'],
            'answer': thread_master[-1]['message'],
        })

    return thread_master, set_answered
