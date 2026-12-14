class CorrectionSystem:
    def __init__(self, display_duration=2.0):
        self.current_text = ""
        self.last_non_empty_text = ""

        self.last_update_time = None # referred to start time of a new non empty string
        self.display_duration_ms = display_duration*1000  # seconds to keep text on screen

    def reset(self):
        self.current_text = ""
        self.last_non_empty_text = ""
        self.last_update_time = None

    def update(self, graph_result, curr_time):
        
        if curr_time is None:
            return self.current_text
        
        # Display duration
        elapsed = (curr_time - self.last_update_time) if self.last_update_time is not None else self.display_duration_ms
        if elapsed < self.display_duration_ms:
            #print(f'Timer not expired yet, returning {self.current_text}')
            return self.current_text

        current_errors = []
        if graph_result and 'corrections_needed' in graph_result:
            current_errors = graph_result['corrections_needed']
    
        # Determine correction
        if not current_errors:
            correction = ""
        else:
            # Sort by severity, then priority
            best_error = sorted(current_errors, key=lambda x: (x.get('severity', 0), x.get('priority', 0)), reverse=True)[0]
            correction = best_error.get('correction_desc', 'Correction needed')

        #print(f'correction: {correction if correction else "empty"}')
        if correction:
            # Avoid frequent repetitions of same correction
            if correction == self.last_non_empty_text and elapsed < self.display_duration_ms * 2.5:
                self.current_text = ""
            # Update if correction is new or enough time has elapsed
            elif correction != self.current_text or correction == self.last_non_empty_text:
                self.current_text = correction
                self.last_non_empty_text = correction
                self.last_update_time = curr_time
        else:
            self.current_text = ""

        return self.current_text
