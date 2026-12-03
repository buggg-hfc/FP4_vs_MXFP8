import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deepseek_numeric import ram_work as rw


class RamWork(unittest.TestCase):
    def test_tmpfs_and_no_disk_fallback(self):
        with TemporaryDirectory(dir='/dev/shm') as tmp:
            folder = Path(tmp)/'nested'
            p = rw.plan_ram_work(folder,1,1,1)
            self.assertEqual(p.work_dir,folder)
            self.assertGreater(p.available_tmpfs_bytes,0)
            self.assertTrue(p.as_dict()['cpu_count']>=1)
            with patch.object(rw,'_free',return_value=80*rw.GIB), patch.object(
                    rw,'_resources',return_value=(32,400*rw.GIB)):
                self.assertEqual(rw.operand_worker_count(folder,8,4),2)
            with patch.object(rw,'_free',return_value=300*rw.GIB), patch.object(
                    rw,'_resources',return_value=(32,16*rw.GIB)):
                self.assertEqual(rw.operand_worker_count(folder,8,4),1)
            rw.check_write_space(folder,8)
            with self.assertRaisesRegex(OSError,'内存暂存不足'):
                rw.check_write_space(folder,p.available_tmpfs_bytes+1)
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            mounts = [rw.Mount(Path('/'),Path('/'),'tmpfs',frozenset()),
                      rw.Mount(base,Path('/'),'ext4',frozenset())]
            with patch.object(rw,'_mounts',return_value=mounts), self.assertRaisesRegex(ValueError,'ext4'):
                rw.plan_ram_work(base/'must_not_exist')
            self.assertFalse((base/'must_not_exist').exists())

    def test_visible_hierarchy_constraints(self):
        with TemporaryDirectory() as tmp:
            controller = Path(tmp)
            child = controller/'my_job'
            child.mkdir()
            files = {'memory.max':'1048576','memory.current':'4096','cpu.max':'150000 100000'}
            for k,v in files.items():
                (controller/k).write_text(v)
            for k,v in {'memory.max':'max','memory.current':'15','cpu.max':'max 100000'}.items():
                (child/k).write_text(v)
            mounts = [rw.Mount(controller,Path('/host/container'),'cgroup2',frozenset())]
            for membership in ('/host/container/my_job','/my_job'):
                with patch.object(Path,'read_text',return_value='0::'+membership):
                    paths = rw._cgroup_paths(mounts)
                self.assertEqual(paths,{('unified',child),('unified',controller)})
                self.assertEqual(rw._resources(paths),(1,1048576-4096))
            # V1 resource limits may belong to the very same controller mount.
            mounts = [rw.Mount(controller,Path('/'),'cgroup',frozenset(('cpu','cpuacct','memory')))]
            with patch.object(Path,'read_text',return_value='2:cpu,cpuacct,memory:/my_job'):
                paths = rw._cgroup_paths(mounts)
            for k in ('cpu','memory'):
                for directory in (controller,child):
                    self.assertIn((k,directory),paths)
            for k,v in {'memory.limit_in_bytes':'100000','memory.usage_in_bytes':'225',
                        'cpu.cfs_quota_us':'100000','cpu.cfs_period_us':'100000'}.items():
                (child/k).write_text(v)
            self.assertEqual(rw._resources(paths),(1,100000-225))

    def test_plan_with_room_and_small_valid_capture(self):
        cfg=rw._choose(72,600*rw.GIB,300*rw.GIB,None,None,None)
        self.assertEqual(cfg,(4,8,8,()))
        small=rw._choose(2,2*rw.GIB,1*rw.GIB,None,None,None)
        self.assertEqual(small[:3],(1,1,2))
        self.assertTrue(small[3])
        custom=rw._choose(4,8*rw.GIB,1*rw.GIB,2,2,8)
        self.assertEqual(custom[:3],(2,2,8))
        self.assertTrue(custom[3])
        with self.assertRaises(ValueError):
            rw._choose(72,600*rw.GIB,300*rw.GIB,None,0,4)
        with patch.dict(os.environ,{},clear=False):
            rw.apply_thread_limits(3)
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'],'3')
            self.assertEqual(os.environ['OMP_NUM_THREADS'],'3')


if __name__=='__main__':
    unittest.main()
