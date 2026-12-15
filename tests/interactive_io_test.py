"""Complete, job-scoped native previews and one-shot replies."""
import io
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motoko_core.interactive_io import (InputManager, install_routing, native_input,
    input_available, cancellation, PREVIEW)


class Tests(unittest.TestCase):
    def setUp(self):
        self.notes=[]
        self.controller=SimpleNamespace(conv={'id':'fixture'},running=True,
            put_event=self.notes.append)
        install_routing()
        self.manager=InputManager(self.controller)
        self.addCleanup(self.manager.cancel_all)

    def until(self,predicate):
        until=time.monotonic()+3
        while time.monotonic()<until:
            if predicate(): return
            time.sleep(.005)
        self.fail('native prompt did not reach expected state')

    def test_concurrent_job_previews_never_mix_and_replies_are_single_use(self):
        results={}
        def run(label):
            with self.manager.command(label):
                print('COMPLETE PREVIEW '+label)
                results[label]=native_input(label+'? ')
        threads=[threading.Thread(target=run,args=(label,)) for label in ('A','B')]
        for thread in threads: thread.start()
        self.until(lambda:len(self.manager.snapshot())==2)
        prompts={row['label']:row for row in self.manager.snapshot()}
        self.assertEqual(prompts['A']['preview'],'COMPLETE PREVIEW A\nA? ')
        self.assertEqual(prompts['B']['preview'],'COMPLETE PREVIEW B\nB? ')
        with self.assertRaises(ValueError): self.manager.reply(prompts['A']['id'],prompts['B']['job'],'wrong')
        for label,row in prompts.items(): self.manager.reply(row['id'],row['job'],label+' reply')
        for thread in threads: thread.join(2)
        self.assertEqual(results,{'A':'A reply','B':'B reply'})
        for row in prompts.values():
            with self.assertRaises(ValueError): self.manager.reply(row['id'],row['job'],'duplicate')

    def test_cancel_and_conversation_change_never_become_consent(self):
        errors=[]
        def run():
            try:
                with self.manager.command('cancelled'):
                    native_input('Approve? ')
            except BaseException as error: errors.append(error)
        thread=threading.Thread(target=run);thread.start()
        self.until(lambda:bool(self.manager.snapshot()))
        row=self.manager.snapshot()[0]
        self.controller.conv={'id':'changed'}
        with self.assertRaises(ValueError): self.manager.reply(row['id'],row['job'],'yes')
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors and str(errors[0])=='__motoko_stopped__')

    def test_oversize_preview_refuses_before_a_confirmation_exists(self):
        with self.assertRaises(ValueError):
            with self.manager.command('overflow'):
                print('x'*(PREVIEW+1))
                native_input('yes? ')
        self.assertEqual(self.manager.snapshot(),[])

    def test_noninteractive_oversize_output_has_an_explicit_bounded_result(self):
        with self.manager.command('output overflow'):
            print('x'*(PREVIEW+1))
        self.assertEqual(len(self.notes),1)
        self.assertEqual(self.notes[0][0],'native_command_note')
        self.assertIn('exceeded preview capacity',self.notes[0][2])
        self.assertLess(len(self.notes[0][2]),200)

    def test_captured_owner_is_checked_before_the_callable_can_start(self):
        owner=self.manager.capture_owner()
        self.controller.conv={'id':'other'}
        with self.assertRaisesRegex(RuntimeError,'__motoko_stopped__'):
            with self.manager.command('delayed',captured_owner=owner):
                self.fail('stale callable executed')
        self.assertEqual(self.manager.snapshot(),[])

    def test_cancel_before_command_start_never_executes_the_callable(self):
        event=threading.Event();event.set()
        with cancellation(event),self.assertRaisesRegex(RuntimeError,'__motoko_stopped__'):
            with self.manager.command('already cancelled'):
                self.fail('cancelled callable executed')

    def test_normal_input_still_uses_original_builtin(self):
        with patch('builtins.input',return_value='native local reply') as original:
            self.assertEqual(native_input('Original prompt> '),'native local reply')
            original.assert_called_once_with('Original prompt> ')


if __name__=='__main__': unittest.main()
