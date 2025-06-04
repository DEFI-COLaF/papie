"""Original source code taken from pie.trainer: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/trainer.py"""


class TaskScheduler(object):
    """
    Track scores
    """
    def __init__(
            self,
            tasks: list,
            include_lm: bool,
            factor=0.5,  # How much to downweigh non-improving tasks
            patience=0,
            threshold=0,
            min_weight=0,
            lm_schedule: dict = None,
    ):
        self.tasks = {}
        # preprocess tasks
        target_task = None
        for task in tasks:
            # add schedule and target
            self.tasks[task['name']] = task.get('schedule', {})
            if task.get('target'):
                target_task = task["name"]

        # add task data for lm loss
        self.is_pretraining = not target_task
        if include_lm:
            self.tasks['lm_fwd'] = lm_schedule
            self.tasks['lm_bwd'] = lm_schedule
            self.tasks['lm_fwd']['target'] = self.is_pretraining

        # Remove target task - loss weight is not meant to change
        if not self.is_pretraining:
            del self.tasks[target_task]

        # Add indicators for each task: steps, mode, weight, best
        for task, tdata in self.tasks.items():
            # set step counter (how many epochs since its score hasn't improved)
            tdata['steps'] = 0
            # set default task mode
            tdata['mode'] = tdata.get('mode', 'max')
            # set initial weight
            tdata['weight'] = tdata.get('weight', 1.0)
            # set initial best
            tdata['best'] = -float('inf') if tdata['mode'] == 'max' else float('inf')

        # task schedule
        self.patience = patience
        self.factor = factor
        self.threshold = threshold
        self.min_weight = min_weight

    def __repr__(self):
        # task scheduler
        output = (
            '<TaskScheduler patience="{}" factor="{}" ' +
            'threshold="{}" min_weight="{}">').format(
                self.patience, self.factor, self.threshold, self.min_weight)

        for task, values in self.tasks.items():
            output += '\n    <Task name="{}" '.format(task)
            output += ' '.join(
                '{}="{}"'.format(key, val) for key, val in values.items())
            output += '/>'
        output += '\n</TaskScheduler>'

        return output

    def is_best(self, task, value):
        threshold = self.tasks[task].get('threshold', self.threshold)
        mode = self.tasks[task]['mode']
        if mode.lower() == 'max':
            return value > (self.tasks[task]['best'] + threshold)
        elif mode.lower() == 'min':
            return value < (self.tasks[task]['best'] - threshold)
        else:
            raise ValueError("Wrong mode value [{}] for task: {}".format(mode, task))

    def step(self, scores):
        """
        Advance schedule step based on dev scores
        """
        if self.is_pretraining:
            return  # No updates of the loss weights when pretraining

        for task, score in scores.items():
            if task not in self.tasks:
                # ignore - e.g. target task
                continue

            # check if we improve
            if self.is_best(task, score):
                self.tasks[task]['best'] = score
                self.tasks[task]['steps'] = 0
            else:
                self.tasks[task]['steps'] += 1

            # check if we need to decrease the task loss weight
            patience = self.tasks[task].get('patience', self.patience)
            if self.tasks[task]['steps'] >= patience:
                # update task loss weight
                factor = self.tasks[task].get('factor', self.factor)
                new_weight = self.tasks[task]['weight'] * factor
                min_weight = self.tasks[task].get('min_weight', self.min_weight)
                self.tasks[task]['weight'] = max(new_weight, min_weight)

    def get_weights(self):
        return {task: self.tasks[task]['weight'] for task in self.tasks}
