from agentforge.agent import Agent
from agentforge.utils.parsing_processor import ParsingProcessor
from .ParsingAgent import ParsingAgent
from Utilities.Parsers import MessageParser
from collections import OrderedDict
import re


def parse_markdown_to_dict(markdown_text):
    parsed_dict = OrderedDict()
    current_heading = None
    content_lines = []

    lines = markdown_text.split('\n')
    for line in lines:
        # Check if the line is a heading (e.g., starts with '### ')
        if line.startswith('### '):
            # If we're already tracking content under a heading, save it
            if current_heading is not None:
                parsed_dict[current_heading] = '\n'.join(content_lines).strip()
                content_lines = []
            # Update the current heading
            current_heading = line[4:].strip()
        else:
            # If a heading has been found, collect the content
            if current_heading is not None:
                content_lines.append(line)
    # After the loop, save the content for the last heading
    if current_heading is not None:
        parsed_dict[current_heading] = '\n'.join(content_lines).strip()

    return parsed_dict


class ChatAgent(Agent):
    parser = MessageParser
    parsing_utils = ParsingProcessor()
    parser_agent = ParsingAgent()
    max_parsing_attempts = 3  # Set the maximum number of parsing attempts
    max_generation_attempts = 3  # Set the maximum number of generation attempts

    def process_data(self):
        # --- Message payload (optional) ---
        # Idle/estate agents run with no Discord message; everything here degrades to
        # None rather than crashing. The prompts only reference what they need.
        chat_message = self.template_data.get('messages') or {}
        self.template_data['new_messages'] = self.parser.format_messages(chat_message) if chat_message else None
        self.template_data['chat_message'] = chat_message.get('message')
        self.template_data['username'] = chat_message.get('author')

        # --- Cognition payload (optional sub-dicts) ---
        cognition = self.template_data.get('cognition') or {}
        thought = cognition.get('thought') or {}
        theory = cognition.get('theory') or {}
        generate = cognition.get('generate') or {}
        reflect = cognition.get('reflect') or {}
        vane = cognition.get('vane_response') or {}
        image_desc_payload = cognition.get('image_description') or {}

        self.template_data['kb'] = cognition.get('kb')
        self.template_data['scratchpad'] = cognition.get('scratchpad')
        self.template_data['emotion'] = thought.get('Emotion')
        self.template_data['self_advocacy'] = thought.get('Self Advocacy')
        self.template_data['reason'] = thought.get('Reason')
        self.template_data['thought'] = thought.get('Inner Thought')
        self.template_data['what'] = theory.get("What", "Unknown.")
        self.template_data['why'] = theory.get("Why", "Not enough information.")
        self.template_data['query'] = theory.get("Query")
        self.template_data['response'] = generate.get('result')
        self.template_data['response_commentary'] = generate.get('OptionalReflection')
        self.template_data['choice'] = reflect.get("Choice")
        self.template_data['reflection_reason'] = reflect.get("Reason")
        self.template_data['feedback'] = reflect.get("Feedback")
        self.template_data['self_scratchpad'] = cognition.get('self_scratchpad')
        self.template_data['image_description'] = image_desc_payload.get('result')
        self.template_data['answer'] = vane.get(
            "answer",
            "The response is unreadable and broken, like a glitch. Something must be causing interference."
        )

        # --- DYNAMIC ESTATE ROOM SETTING ---
        # Chat path: infer the room from the message's channel_id.
        # Idle path: the room is passed explicitly as `room_name`.
        # Either way we write onto the persona dict that actually gets rendered
        # (template_data['persona']), which on the idle path is the persona_file kwarg.
        persona_td = self.template_data.get('persona')
        if isinstance(persona_td, dict):
            estate_rooms = persona_td.get('EstateRooms') or self.persona.get('EstateRooms', {})
            explicit_room = self.template_data.get('room_name')
            if explicit_room and explicit_room in estate_rooms:
                room_data = estate_rooms[explicit_room]
                persona_td['Location'] = explicit_room
                persona_td['Setting'] = room_data.get('Description', persona_td.get('Setting'))
            else:
                channel_id = chat_message.get('channel_id')
                for room_name, room_data in estate_rooms.items():
                    if room_data.get('channel_id') == channel_id:
                        persona_td['Location'] = room_name
                        persona_td['Setting'] = room_data.get('Description', persona_td.get('Setting'))
                        break
        # -----------------------------------

        # Hook for subclasses to set / adjust any additional template data before
        # rendering. No-op by default. Override this (NOT process_data) in subclasses
        # so they keep image handling and the standard variable wiring above.
        self.process_custom_data()

        def _ordered_unique(seq):
            seen, out = set(), []
            for x in seq:
                if x and x not in seen:
                    seen.add(x)
                    out.append(x)
            return out

        self.images = _ordered_unique(
            (self.template_data.get('memory_image_urls') or [])    # recalled (often older)
            + (self.template_data.get('history_image_urls') or [])  # recent channel
            + (self.template_data.get('image_urls') or [])          # current message — LAST
        )
        self.process_attachments(chat_message)

    def process_custom_data(self):
        """
        Hook for subclasses to set additional template data before prompt rendering.

        No-op by default. ChatAgent subclasses (e.g. the idle estate agents) override
        this instead of overriding process_data, so they inherit image handling and the
        standard variable wiring while still injecting their own context.
        """
        pass

    def parse_result(self):
        self.logger.log(f"{self.agent_name} Results:\n{self.result}", 'debug', 'o7')
        generation_attempts = 0
        max_generation_attempts = self.max_generation_attempts

        while generation_attempts < max_generation_attempts:
            result_str = str(self.result)
            # If there's a </think>, drop everything up to and including it,
            # whether or not an opening <think> is present.
            parts = result_str.split("</think>", 1)
            if len(parts) == 2:
                result_str = parts[1]
            parsing_attempts = 0
            max_attempts = self.max_parsing_attempts

            try:
                expected_format = self.retrieve_response_format()
                if expected_format:
                    while parsing_attempts < max_attempts:
                        parsed_result = self.attempt_parsing_and_validation(result_str, expected_format)
                        if parsed_result:
                            # Parsing and validation succeeded
                            self.parsed_result = parsed_result
                            self.parsed_result['result'] = result_str
                            return
                        else:
                            parsing_attempts += 1
                            self.logger.log(f"Parsing attempt {parsing_attempts} failed.", 'info')
                            if parsing_attempts >= max_attempts:
                                break  # Break out of parsing loop to retry generation
                            else:
                                self.logger.log("Attempting to parse with ParsingAgent.", 'info')
                                # Call the ParsingAgent to attempt parsing
                                result_str = self.run_parsing_agent(result_str)

                                # Use regex to check for the invalid text pattern anywhere in the result
                                if result_str is None or re.search(r"\*\*\[INVALID TEXT: Unable to parse]\*\*",
                                                                   result_str):
                                    self.logger.log("ParsingAgent failed to reformat the response.", 'info')
                                    break  # Break out of parsing loop to retry generation
                                # Continue the loop with the new result_str

                else:
                    self.parsed_result = {}
                    self.parsed_result['result'] = result_str
                    return
                # After parsing attempts exhausted or failed, increment generation_attempts and rerun the LLM
                generation_attempts += 1
                if generation_attempts >= max_generation_attempts:
                    error_message = "Parsing Error: Unable to parse result into expected format after maximum generation attempts."
                    self.parsed_result = {'error': error_message}
                    return
                else:
                    self.logger.log("Re-running LLM to generate a new response.", 'info')
                    # Rerun the LLM to get a new response
                    self.run_model()
                    # The result of LLM is stored in self.parsed_result, so we can continue
            except Exception as e:
                self.handle_parsing_error(result_str, e)
                return  # Exit after handling exception

    def attempt_parsing_and_validation(self, result_str, expected_format):
        """
        Attempts to parse the result_str and validate it against the expected_format.
        Returns the parsed result if successful, or None if unsuccessful.
        """
        parsed_result = self.parse_agent_result(result_str)
        if parsed_result is None or parsed_result is {}:
            self.logger.log("Parsing Error: Unable to parse result into dictionary.", 'error')
            return None

        # Validate the parsed result against the expected format
        if expected_format:
            validation_errors = self.compare_dict_keys(expected_format, parsed_result)
            if validation_errors:
                self.logger.log("Validation failed.", 'info')
                return None
            else:
                self.logger.log("Parsed result matches the expected format.", 'info')
                return parsed_result
        else:
            self.logger.log("No expected format to validate against.", 'warning')
            return parsed_result

    def retrieve_response_format(self):
        """
        Retrieves and parses the expected response format from agent data.
        Returns the expected format as a dictionary.
        """
        response_format_markdown = self.get_response_format_markdown()
        if response_format_markdown:
            # Extract and parse the expected format
            expected_format = parse_markdown_to_dict(response_format_markdown)
            return expected_format

        self.logger.log("No response format specified in prompts.", 'warning')
        return None

    def get_response_format_markdown(self):
        """
        Retrieves the Response Format markdown from agent data.
        Returns the markdown string or None if not found.
        """
        response_format = self.prompt_template['system'].get("Response Format")
        if not response_format:
            response_format = self.prompt_template['user'].get("Response Format")

        if response_format:
            # Extract the Markdown code block from the response format
            _, response_format_markdown = self.parsing_utils.extract_code_block(response_format)
            return response_format_markdown

        return None

    def parse_agent_result(self, result_str):
        """
        Parses the agent's result string into a dictionary.
        Returns the parsed result dictionary.
        """
        _, cleaned_results = self.parsing_utils.extract_code_block(result_str)
        parsed_result = parse_markdown_to_dict(cleaned_results)
        if parsed_result is None or not isinstance(parsed_result, dict):
            self.logger.log("Parsing Error: Unable to parse result into dictionary.", 'error')
            return None
        return parsed_result

    def compare_dict_keys(self, expected, actual, path=''):
        """
        Recursively compares the keys of two dictionaries.
        Returns a list of error messages for any discrepancies found.
        """
        errors = []

        # Safely parse the optional keys string from self.persona into a list
        optional_keys = []
        if hasattr(self, 'persona') and isinstance(self.persona, dict):
            optional_str = self.persona.get('Optional Fields')
            if optional_str:
                optional_keys = [k.strip() for k in str(optional_str).split(',')]

        for key in expected:
            if key not in actual:
                if key not in optional_keys:
                    errors.append(f"Missing key: {path + key}")
            else:
                if isinstance(expected[key], dict) and isinstance(actual[key], dict):
                    errors.extend(self.compare_dict_keys(expected[key], actual[key], path + key + '.'))
                elif isinstance(expected[key], dict) != isinstance(actual[key], dict):
                    errors.append(f"Type mismatch at key: {path + key}")
        for key in actual:
            if key not in expected:
                errors.append(f"Unexpected key: {path + key}")
        return errors

    def run_parsing_agent(self, result_str):
        """
        Calls the ParsingAgent to attempt to reformat the result into the expected format.
        Returns the new result string, or None if unsuccessful.
        """
        try:
            # Prepare the input for the ParsingAgent
            response_format_markdown = self.get_response_format_markdown()

            if not response_format_markdown:
                self.logger.log("No response format available for ParsingAgent.", 'warning')
                return None

            # Call the ParsingAgent
            parsing_agent_result = self.parser_agent.run(target_structure=response_format_markdown, text=result_str)

            # The ParsingAgent returns a corrected result string
            return parsing_agent_result

        except Exception as e:
            self.logger.log(f"Error during ParsingAgent execution: {e}", 'error')
            return None

    def handle_parsing_error(self, result_str, exception):
        """
        Handles exceptions during parsing and logs the error.
        """
        self.logger.parsing_error(result_str, exception)
        self.parsed_result = {'error': f'Exception during parsing: {str(exception)}'}

    def save_result(self):
        pass

    def process_attachments(self, chat_message):
        """
        Collect the CURRENT message's IMAGE attachment links into
        self.template_data['filenames'] (the '{username} has sent the following images:'
        block). Images only, current message only; None if there are none.
        """
        IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.gif', '.webp')
        links = []
        if isinstance(chat_message, dict) and isinstance(chat_message.get('attachments'), list):
            for attachment in chat_message['attachments']:
                url = getattr(attachment, 'url', None)
                name = (getattr(attachment, 'filename', '') or '').lower()
                ctype = getattr(attachment, 'content_type', '') or ''
                if url and (ctype.startswith('image/') or name.endswith(IMAGE_EXTS)):
                    links.append(url)
        self.template_data['filenames'] = ", ".join(links) if links else None
        return self.template_data['filenames']