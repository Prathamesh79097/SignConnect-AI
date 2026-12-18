
package com.signconnect.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.signconnect.entity.Lesson;

public interface LessonRepository extends JpaRepository<Lesson, Long> {

    List<Lesson> findByActiveTrue();

    List<Lesson> findByLevelAndActiveTrue(String level);
}
